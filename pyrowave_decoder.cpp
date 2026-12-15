// Copyright (c) 2025 Hans-Kristian Arntzen
// SPDX-License-Identifier: MIT
#include "pyrowave_decoder.hpp"
#include "device.hpp"
#include "buffer.hpp"
#include "image.hpp"
#include "math.hpp"
#include "pyrowave_common.hpp"
#include <algorithm>

namespace PyroWave
{
using namespace Granite;
using namespace Vulkan;

static constexpr uint32_t VendorIDApple = 0x106bu;

struct DequantizerPushData
{
	ivec2 resolution;
	int32_t output_layer;
	int32_t block_offset_32x32;
	int32_t block_stride_32x32;
};

static VkDeviceSize align_up_size(VkDeviceSize value, VkDeviceSize alignment)
{
	return ((value + alignment - 1) / alignment) * alignment;
}

static bool supports_cached_uma_upload(const Device &dev)
{
	if (dev.get_gpu_properties().deviceType != VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU)
		return false;

	auto &mem_props = dev.get_memory_properties();
	VkMemoryPropertyFlags cached_host =
		VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
		VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
	for (uint32_t i = 0; i < mem_props.memoryTypeCount; i++)
		if ((mem_props.memoryTypes[i].propertyFlags & cached_host) == cached_host)
			return true;

	return false;
}

struct Decoder::Impl final : public WaveletBuffers
{
	struct ActiveBlockEntry
	{
		uint32_t coord;
		uint32_t offset;
	};

	struct UMASlot
	{
		BufferHandle buffer;
		uint64_t submitted_epoch = 0;
	};

	struct UMAUpload
	{
		bool enabled = false;
		bool submitted = false;
		bool offset_synced_to_cpu = false;
		uint32_t last_frame_ctx = UINT32_MAX;
		uint64_t frame_epoch = 0;
		int active_slot = -1;
		std::vector<UMASlot> slots;
		BufferHandle buffer;
		VkDeviceSize ssbo_align = 64;
		VkDeviceSize offset_size = 0;
		VkDeviceSize active_blocks_offset = 0;
		VkDeviceSize active_blocks_size = 0;
		VkDeviceSize trailing_reserve = 0;
		VkDeviceSize payload_offset = 0;
		VkDeviceSize submitted_bytes = 0;
		VkDeviceSize payload_initial_bytes = 0;
		uint8_t *base_ptr = nullptr;
		uint32_t *payload_ptr = nullptr;
		uint32_t *offset_ptr = nullptr;
		size_t payload_written_words = 0;
		size_t payload_cap_words = 0;
	} uma;

	BufferHandle dequant_offset_buffer, payload_data, active_blocks_buffer;
	BufferViewHandle payload_u32_view, payload_u16_view, payload_u8_view;

	// Turbo-hacky path.
	DeviceAllocationOwnerHandle linear_memory;
	ImageHandle payload_r8_image, payload_r16_image, payload_r32_image;
	bool need_image_transition = true;

	std::vector<uint32_t> dequant_offset_buffer_cpu;
	std::vector<uint32_t> payload_data_cpu;
	// Per-block lookup packed into 4 bytes:
	// [11:0] bx, [23:12] by, [25:24] band, [27:26] component, [30:28] level.
	std::vector<uint32_t> block_lookup;
	std::vector<ActiveBlockEntry> active_block_list[NumComponents][DecompositionLevels];
	uint32_t active_block_offset[NumComponents][DecompositionLevels] = {};
	uint32_t active_hf_blocks[NumComponents][DecompositionLevels] = {};
	bool subgroup_ballot_mask = false;
	bool prewarmed_idwt_intermediate = false;
	bool prewarmed_idwt_final = false;
	float prewarmed_range_scale = 0.0f;
	int decoded_blocks = 0;
	int total_blocks_in_sequence = 0;
	uint32_t last_seq = UINT32_MAX;
	bool decoded_frame_for_current_sequence = false;
	bool is_clean = false;

	bool push_packet(const void *data, size_t size);
	bool push_spans(const Decoder::PacketSpan *spans, size_t num_spans, bool skip_padding_records);
	bool decode(CommandBuffer &cmd, const ViewBuffers &views);
	bool decode_is_ready(bool allow_partial_frame) const;
	bool decode_is_ready(bool allow_partial_frame, int pristine_bands, float received_ratio,
	                     const uint32_t *active_block_mask, size_t word_count) const;
	bool has_pristine_bands(int bands, const uint32_t *active_block_mask, size_t word_count) const;

	bool decode_packet(const BitstreamHeader *header);

	bool dequant(CommandBuffer &cmd);
	bool idwt(CommandBuffer &cmd, const ViewBuffers &views);
	bool idwt_fragment(CommandBuffer &cmd, const ViewBuffers &views);
	void init_block_meta() override;
	void clear();

	void upload_payload(CommandBuffer &cmd);
	bool upload_payload_uma(CommandBuffer &cmd);
	void init_uma_upload();
	void advance_uma_frame_epoch();
	uint32_t *uma_offset_table();
	BufferHandle create_uma_buffer(VkDeviceSize size, VkBufferUsageFlags usage, const char *name);
	BufferHandle create_uma_slot_buffer(VkDeviceSize payload_bytes);
	void begin_uma_write();
	void discard_uma_write();
	uint32_t count_active_hf_blocks() const;
	void pack_active_blocks(ActiveBlockEntry *dst);
	void prewarm_packed_idwt_pipelines(CommandBuffer &cmd, int prec, float range_scale);

	void check_linear_texture_support();
};

Decoder::Decoder()
{
	impl.reset(new Impl);
}

Decoder::~Decoder()
{
	if (impl)
		impl->discard_uma_write();
}

void Decoder::Impl::upload_payload(CommandBuffer &cmd)
{
	VkDeviceSize required_size = payload_data_cpu.size() * sizeof(uint32_t);

	// Avoid edge case OOB access without robustness on the payload buffer during dequant.
	VkDeviceSize required_size_padded = required_size + 16;

	if (!payload_data || required_size_padded > payload_data->get_create_info().size)
	{
		BufferCreateInfo bufinfo;
		bufinfo.size = std::max<VkDeviceSize>(64 * 1024, required_size_padded * 2);
		bufinfo.usage =
			VK_BUFFER_USAGE_TRANSFER_DST_BIT |
			VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
			VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT;
		bufinfo.domain = BufferDomain::Device;
		payload_data = device->create_buffer(bufinfo);
		device->set_name(*payload_data, "payload-data");

		if (use_readonly_texel_buffer)
		{
			BufferViewCreateInfo view_info = {};
			view_info.buffer = payload_data.get();
			view_info.range = VK_WHOLE_SIZE;

			view_info.format = VK_FORMAT_R8_UINT;
			payload_u8_view = device->create_buffer_view(view_info);
			view_info.format = VK_FORMAT_R16_UINT;
			payload_u16_view = device->create_buffer_view(view_info);
			view_info.format = VK_FORMAT_R32_UINT;
			payload_u32_view = device->create_buffer_view(view_info);
		}

		// This shouldn't happen to demote to texel buffers if we need to deal with massive gigantic payloads.
		payload_r8_image.reset();
		payload_r16_image.reset();
		payload_r32_image.reset();
	}

	if (need_image_transition)
	{
		cmd.begin_barrier_batch();
		const Image *imgs[] = { payload_r8_image.get(), payload_r16_image.get(), payload_r32_image.get() };
		for (auto *img : imgs)
		{
			if (img)
			{
				cmd.image_barrier(*img, VK_IMAGE_LAYOUT_PREINITIALIZED, VK_IMAGE_LAYOUT_GENERAL,
				                  0, 0, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
			}
		}
		cmd.end_barrier_batch();
		need_image_transition = false;
	}

	if (!payload_data_cpu.empty())
		memcpy(cmd.update_buffer(*payload_data, 0, required_size), payload_data_cpu.data(), required_size);
}

void Decoder::Impl::advance_uma_frame_epoch()
{
	uint32_t cur_ctx = device->get_current_frame_context();
	if (cur_ctx != uma.last_frame_ctx)
	{
		uma.last_frame_ctx = cur_ctx;
		uma.frame_epoch++;
	}
}

uint32_t Decoder::Impl::count_active_hf_blocks() const
{
	uint32_t total_entries = 0;
	for (int l = 0; l < DecompositionLevels - 1; l++)
		for (int c = 0; c < NumComponents; c++)
			total_entries += active_hf_blocks[c][l];
	return total_entries;
}

void Decoder::Impl::pack_active_blocks(ActiveBlockEntry *dst)
{
	uint32_t entry_offset = 0;
	for (int l = 0; l < DecompositionLevels - 1; l++)
	{
		for (int c = 0; c < NumComponents; c++)
		{
			active_block_offset[c][l] = entry_offset;
			uint32_t count = active_hf_blocks[c][l];
			if (count > 0)
			{
				memcpy(dst + entry_offset, active_block_list[c][l].data(), count * sizeof(ActiveBlockEntry));
				entry_offset += count;
			}
		}
	}
}

void Decoder::Impl::init_uma_upload()
{
	discard_uma_write();
	uma = {};

	uma.enabled = !use_readonly_texel_buffer && !payload_r8_image && supports_cached_uma_upload(*device);
	if (!uma.enabled)
		return;

	const auto &limits = device->get_gpu_properties().limits;
	uma.ssbo_align = std::max<VkDeviceSize>(
		64, std::max(limits.minStorageBufferOffsetAlignment, limits.nonCoherentAtomSize));
	uma.offset_size = VkDeviceSize(block_count_32x32) * sizeof(uint32_t);
	uma.payload_offset = align_up_size(uma.offset_size, uma.ssbo_align);
	uma.active_blocks_size = packed_2x2_wavelets
		? std::max<VkDeviceSize>(64, VkDeviceSize(block_count_32x32) * sizeof(ActiveBlockEntry))
		: 0;
	uma.trailing_reserve = packed_2x2_wavelets ? (uma.ssbo_align + uma.active_blocks_size) : 0;
	uma.payload_initial_bytes = std::max<VkDeviceSize>(
		256 * 1024, VkDeviceSize(aligned_width) * VkDeviceSize(aligned_height) / 2);
	uma.slots.resize(std::max(1u, device->get_num_frame_contexts()) + 1);
	for (auto &slot : uma.slots)
	{
		slot.buffer = create_uma_slot_buffer(uma.payload_initial_bytes);
		if (slot.buffer)
		{
			// Fault pages upfront so early stream frames avoid first-touch allocation stalls.
			if (auto *p = static_cast<uint8_t *>(device->map_host_buffer(*slot.buffer, MEMORY_ACCESS_WRITE_BIT)))
			{
				VkDeviceSize sz = slot.buffer->get_create_info().size;
				for (VkDeviceSize off = 0; off < sz; off += 4096)
					p[off] = 0;
				if (sz > 0)
					p[sz - 1] = 0;
				device->unmap_host_buffer(*slot.buffer, 0);
			}
		}
	}
	dequant_offset_buffer.reset();
	payload_data.reset();
	if (packed_2x2_wavelets)
		active_blocks_buffer.reset();
	LOGI("Using CPU-cached UMA zero-copy uploads.\n");
}

BufferHandle Decoder::Impl::create_uma_buffer(VkDeviceSize size, VkBufferUsageFlags usage, const char *name)
{
	BufferCreateInfo bufinfo;
	bufinfo.size = size;
	bufinfo.usage = usage;
	bufinfo.domain = BufferDomain::UMACachedCoherentPreferDevice;
	auto buf = device->create_buffer(bufinfo);
	if (buf)
		device->set_name(*buf, name);
	return buf;
}

BufferHandle Decoder::Impl::create_uma_slot_buffer(VkDeviceSize payload_bytes)
{
	return create_uma_buffer(
		uma.payload_offset + payload_bytes + uma.trailing_reserve,
		VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
		"decoder-uma-slot");
}

void Decoder::Impl::discard_uma_write()
{
	if (uma.base_ptr && uma.buffer)
	{
		device->unmap_host_buffer(*uma.buffer, 0);
		uma.base_ptr = nullptr;
	}
	uma.offset_ptr = nullptr;
	uma.payload_ptr = nullptr;
	uma.payload_written_words = 0;
	uma.payload_cap_words = 0;
}

void Decoder::Impl::begin_uma_write()
{
	if (!uma.enabled)
		return;

	advance_uma_frame_epoch();

	if (uma.submitted)
	{
		uma.buffer.reset();
		uma.active_slot = -1;
		uma.submitted = false;
		uma.submitted_bytes = 0;

		uint64_t num_ctx = std::max(1u, device->get_num_frame_contexts());
		for (size_t i = 0; i < uma.slots.size(); i++)
		{
			if (uma.slots[i].submitted_epoch == 0 ||
			    uma.frame_epoch >= uma.slots[i].submitted_epoch + num_ctx)
			{
				uma.active_slot = int(i);
				uma.buffer = uma.slots[i].buffer;
				break;
			}
		}
	}
	else if (uma.active_slot < 0 && !uma.buffer && !uma.slots.empty())
	{
		uma.active_slot = 0;
		uma.buffer = uma.slots[0].buffer;
	}

	uma.payload_written_words = 0;
	uma.payload_cap_words = 0;

	if (!uma.buffer)
	{
		uma.buffer = create_uma_slot_buffer(uma.payload_initial_bytes);
		if (uma.active_slot >= 0)
			uma.slots[uma.active_slot].buffer = uma.buffer;
	}

	if (!uma.base_ptr && uma.buffer)
	{
		uma.base_ptr = static_cast<uint8_t *>(device->map_host_buffer(
			*uma.buffer, MEMORY_ACCESS_WRITE_BIT));
	}

	if (uma.base_ptr && uma.buffer)
	{
		uma.offset_ptr = reinterpret_cast<uint32_t *>(uma.base_ptr);
		uma.payload_ptr = reinterpret_cast<uint32_t *>(uma.base_ptr + uma.payload_offset);
		VkDeviceSize buf_size = uma.buffer->get_create_info().size;
		VkDeviceSize usable = buf_size > (uma.payload_offset + uma.trailing_reserve)
			? (buf_size - uma.payload_offset - uma.trailing_reserve)
			: 0;
		uma.payload_cap_words = size_t(usable / sizeof(uint32_t));
	}
	else
	{
		uma.offset_ptr = nullptr;
		uma.payload_ptr = nullptr;
	}
}

uint32_t *Decoder::Impl::uma_offset_table()
{
	if (uma.offset_ptr)
		return uma.offset_ptr;

	if (uma.enabled && uma.submitted && !uma.offset_synced_to_cpu && uma.buffer)
	{
		auto *prev = static_cast<const uint32_t *>(device->map_host_buffer(
			*uma.buffer, MEMORY_ACCESS_READ_BIT, 0, uma.offset_size));
		if (prev)
		{
			memcpy(dequant_offset_buffer_cpu.data(), prev, size_t(uma.offset_size));
			device->unmap_host_buffer(*uma.buffer, MEMORY_ACCESS_READ_BIT, 0, uma.offset_size);
		}
		uma.offset_synced_to_cpu = true;
	}

	return dequant_offset_buffer_cpu.data();
}

bool Decoder::Impl::upload_payload_uma(CommandBuffer &cmd)
{
	advance_uma_frame_epoch();

	VkDeviceSize tail_size = payload_data_cpu.size() * sizeof(uint32_t);
	uint32_t total_entries = packed_2x2_wavelets ? count_active_hf_blocks() : 0u;
	VkDeviceSize ab_bytes = VkDeviceSize(total_entries) * sizeof(ActiveBlockEntry);

	if (uma.submitted)
	{
		// Late packets arrived for an already-submitted sequence.
		VkDeviceSize prev_bytes = uma.submitted_bytes;
		VkDeviceSize total_size = prev_bytes + tail_size;
		VkDeviceSize total_padded = total_size + 16;

		if (tail_size == 0 && uma.buffer)
		{
			if (uma.active_slot >= 0)
				uma.slots[uma.active_slot].submitted_epoch = uma.frame_epoch;
			return true;
		}

		uma.active_slot = -1;
		auto dst_buf = create_uma_slot_buffer(std::max<VkDeviceSize>(64 * 1024, total_padded * 2));
		if (!dst_buf)
			return false;

		if (uma.offset_size > 0)
		{
			auto *dst = static_cast<uint8_t *>(device->map_host_buffer(*dst_buf, MEMORY_ACCESS_WRITE_BIT));
			if (!dst)
				return false;
			memcpy(dst, dequant_offset_buffer_cpu.data(), size_t(uma.offset_size));
			device->unmap_host_buffer(*dst_buf, MEMORY_ACCESS_WRITE_BIT, 0, uma.payload_offset);
		}

		if (prev_bytes > 0 && uma.buffer)
			cmd.copy_buffer(*dst_buf, uma.payload_offset, *uma.buffer, uma.payload_offset, prev_bytes);
		if (tail_size > 0)
			memcpy(cmd.update_buffer(*dst_buf, uma.payload_offset + prev_bytes, tail_size),
			       payload_data_cpu.data(), size_t(tail_size));
		memset(cmd.update_buffer(*dst_buf, uma.payload_offset + total_size, 16), 0, 16);

		VkDeviceSize ab_offset = align_up_size(uma.payload_offset + total_padded, uma.ssbo_align);
		uma.active_blocks_offset = ab_offset;
		if (total_entries > 0)
		{
			auto *ab_dst = static_cast<ActiveBlockEntry *>(cmd.update_buffer(*dst_buf, ab_offset, ab_bytes));
			pack_active_blocks(ab_dst);
		}

		cmd.barrier(VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
		            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);

		uma.buffer = std::move(dst_buf);
		uma.submitted_bytes = total_size;
		uma.payload_written_words = size_t(total_size / sizeof(uint32_t));
		payload_data_cpu.clear();
		return true;
	}

	VkDeviceSize direct_size = uma.payload_written_words * sizeof(uint32_t);
	VkDeviceSize required_size = direct_size + tail_size;
	VkDeviceSize required_size_padded = required_size + 16;
	VkDeviceSize payload_end = uma.payload_offset + required_size_padded;
	VkDeviceSize ab_offset = align_up_size(payload_end, uma.ssbo_align);
	VkDeviceSize flush_end = total_entries > 0 ? (ab_offset + ab_bytes) : payload_end;
	VkDeviceSize required_buf_size = payload_end + uma.trailing_reserve;
	uma.active_blocks_offset = ab_offset;

	if (!uma.buffer || required_buf_size > uma.buffer->get_create_info().size)
	{
		auto new_buf = create_uma_slot_buffer(std::max<VkDeviceSize>(64 * 1024, required_size_padded * 2));
		if (!new_buf)
			return false;

		auto *dst = static_cast<uint8_t *>(device->map_host_buffer(*new_buf, MEMORY_ACCESS_WRITE_BIT));
		if (!dst)
			return false;

		const uint32_t *src_offsets = uma.offset_ptr ? uma.offset_ptr : dequant_offset_buffer_cpu.data();
		if (uma.offset_size > 0)
			memcpy(dst, src_offsets, size_t(uma.offset_size));
		if (direct_size > 0 && uma.payload_ptr)
			memcpy(dst + uma.payload_offset, uma.payload_ptr, size_t(direct_size));
		if (tail_size > 0)
			memcpy(dst + uma.payload_offset + direct_size, payload_data_cpu.data(), size_t(tail_size));
		memset(dst + uma.payload_offset + required_size, 0, 16);
		if (total_entries > 0)
			pack_active_blocks(reinterpret_cast<ActiveBlockEntry *>(dst + ab_offset));
		device->unmap_host_buffer(*new_buf, MEMORY_ACCESS_WRITE_BIT, 0, flush_end);

		if (uma.base_ptr && uma.buffer)
		{
			device->unmap_host_buffer(*uma.buffer, 0);
			uma.base_ptr = nullptr;
		}
		uma.offset_ptr = nullptr;
		uma.payload_ptr = nullptr;
		uma.buffer = std::move(new_buf);
		if (uma.active_slot >= 0)
			uma.slots[uma.active_slot].buffer = uma.buffer;
	}
	else
	{
		uint8_t *dst = uma.base_ptr;
		if (!dst)
		{
			dst = static_cast<uint8_t *>(device->map_host_buffer(*uma.buffer, MEMORY_ACCESS_WRITE_BIT));
			if (!dst)
				return false;
			if (uma.offset_size > 0)
				memcpy(dst, dequant_offset_buffer_cpu.data(), size_t(uma.offset_size));
		}
		if (tail_size > 0)
			memcpy(dst + uma.payload_offset + direct_size, payload_data_cpu.data(), size_t(tail_size));
		memset(dst + uma.payload_offset + required_size, 0, 16);
		if (total_entries > 0)
			pack_active_blocks(reinterpret_cast<ActiveBlockEntry *>(dst + ab_offset));
		device->unmap_host_buffer(*uma.buffer, MEMORY_ACCESS_WRITE_BIT, 0, flush_end);
		uma.base_ptr = nullptr;
		uma.offset_ptr = nullptr;
		uma.payload_ptr = nullptr;
	}

	uma.submitted = true;
	uma.submitted_bytes = required_size;
	uma.payload_written_words = size_t(required_size / sizeof(uint32_t));
	uma.payload_cap_words = 0;
	payload_data_cpu.clear();
	if (uma.active_slot >= 0)
		uma.slots[uma.active_slot].submitted_epoch = uma.frame_epoch;

	return true;
}

bool Decoder::Impl::decode_packet(const BitstreamHeader *header)
{
	uint32_t *offset_table = uma_offset_table();
	auto &offset = offset_table[header->block_index];
	if (offset != UINT32_MAX)
		return true;

	if (sizeof(*header) / sizeof(uint32_t) > header->payload_words)
	{
		LOGE("payload_words is not large enough.\n");
		return false;
	}

	auto *payload_words = reinterpret_cast<const uint32_t *>(header);
	decoded_blocks++;
	offset = uint32_t(uma.payload_written_words + payload_data_cpu.size());
	const uint32_t lookup = block_lookup[header->block_index];
	const uint32_t bnd = (lookup >> 24) & 3u;
	if (bnd != 0)
	{
		const uint32_t comp = (lookup >> 26) & 3u;
		const uint32_t lvl = (lookup >> 28) & 7u;
		uint32_t idx = active_hf_blocks[comp][lvl]++;
		if (packed_2x2_wavelets && lvl < DecompositionLevels - 1)
			active_block_list[comp][lvl][idx] = { lookup & 0x03ffffffu, offset };
	}

	if (uma.payload_ptr &&
	    !uma.submitted &&
	    payload_data_cpu.empty() &&
	    uma.payload_written_words + header->payload_words + 4 <= uma.payload_cap_words)
	{
		memcpy(uma.payload_ptr + uma.payload_written_words, payload_words,
		       header->payload_words * sizeof(uint32_t));
		uma.payload_written_words += header->payload_words;
	}
	else
	{
		payload_data_cpu.insert(
				payload_data_cpu.end(),
				payload_words,
				payload_words + header->payload_words);
	}

	return true;
}

bool Decoder::Impl::push_packet(const void *data_, size_t size)
{
	auto *data = static_cast<const uint8_t *>(data_);

	if (uma.offset_ptr && uma.payload_ptr && !uma.submitted && payload_data_cpu.empty() && last_seq != UINT32_MAX)
	{
		uint32_t *offset_table = uma.offset_ptr;
		uint32_t *uma_payload = uma.payload_ptr;
		size_t written = uma.payload_written_words;
		const size_t cap = uma.payload_cap_words;
		const uint32_t *lookup_table = block_lookup.data();
		const uint32_t max_blocks = uint32_t(block_count_32x32);
		const bool packed = packed_2x2_wavelets;
		const uint32_t cur_seq = last_seq;
		int dec_blocks = decoded_blocks;

		const uint8_t *run_src = nullptr;
		size_t run_dst_words = 0;
		size_t run_bytes = 0;

		auto flush_run = [&]() {
			if (run_bytes != 0)
			{
				memcpy(uma_payload + run_dst_words, run_src, run_bytes);
				run_bytes = 0;
			}
		};

		while (size >= sizeof(BitstreamHeader))
		{
			BitstreamHeader header;
			memcpy(&header, data, sizeof(header));
			if (header.extended != 0 || header.sequence != cur_seq)
				break;

			const uint32_t words = header.payload_words;
			const size_t packet_size = size_t(words) * sizeof(uint32_t);
			const uint32_t block_index = header.block_index;
			if (words < sizeof(header) / sizeof(uint32_t) || packet_size > size ||
			    block_index >= max_blocks || written + words + 4 > cap)
				break;

			uint32_t &offset = offset_table[block_index];
			if (offset == UINT32_MAX)
			{
				dec_blocks++;
				offset = uint32_t(written);
				const uint32_t lookup = lookup_table[block_index];
				const uint32_t bnd = (lookup >> 24) & 3u;
				if (bnd != 0)
				{
					const uint32_t comp = (lookup >> 26) & 3u;
					const uint32_t lvl = (lookup >> 28) & 7u;
					uint32_t idx = active_hf_blocks[comp][lvl]++;
					if (packed && lvl < DecompositionLevels - 1)
						active_block_list[comp][lvl][idx] = { lookup & 0x03ffffffu, uint32_t(written) };
				}
				if (run_bytes == 0)
				{
					run_src = data;
					run_dst_words = written;
				}
				run_bytes += packet_size;
				written += words;
				if (run_bytes >= 4096)
					flush_run();
			}
			else
			{
				flush_run();
			}

			data += packet_size;
			size -= packet_size;
		}

		flush_run();
		if (dec_blocks != decoded_blocks)
			is_clean = false;
		uma.payload_written_words = written;
		decoded_blocks = dec_blocks;
		if (size == 0)
			return true;
	}

	while (size >= sizeof(BitstreamHeader))
	{
		auto *header = reinterpret_cast<const BitstreamHeader *>(data);

		if (header->extended != 0)
		{
			auto *seq = reinterpret_cast<const BitstreamSequenceHeader *>(header);

			if (sizeof(*header) > size)
			{
				LOGE("Parsing sequence header, but only %zu bytes left to parse.\n", size);
				return false;
			}

			if (seq->chroma_resolution != int(chroma))
			{
				LOGE("Chroma resolution mismatch!\n");
				return false;
			}

			uint8_t diff = (header->sequence - last_seq) & SequenceCountMask;
			if (last_seq != UINT32_MAX && diff > (SequenceCountMask / 2))
			{
				return true;
			}

			if (last_seq == UINT32_MAX || diff != 0)
			{
				if (last_seq != UINT32_MAX || !is_clean)
					clear();
				last_seq = header->sequence;
				is_clean = false;
			}

			if (seq->code == BITSTREAM_EXTENDED_CODE_START_OF_FRAME)
			{
				if (seq->width_minus_1 + 1 != width || seq->height_minus_1 + 1 != height)
				{
					LOGE("Dimension mismatch in seq packet, (%d, %d) != (%d, %d)\n",
					     seq->width_minus_1 + 1, seq->height_minus_1 + 1, width, height);
					return false;
				}

				total_blocks_in_sequence = int(seq->total_blocks);
			}
			else
			{
				LOGE("Unrecognized sequence header mode %u.\n", seq->code);
				return false;
			}

			data += sizeof(*header);
			size -= sizeof(*header);

			continue;
		}

		size_t packet_size = header->payload_words * sizeof(uint32_t);

		if (packet_size > size)
		{
			LOGE("Packet header states %zu bytes, but only %zu bytes left to parse.\n", packet_size, size);
			return false;
		}

		bool restart;

		if (last_seq == UINT32_MAX)
		{
			restart = true;
		}
		else
		{
			uint8_t diff = (header->sequence - last_seq) & SequenceCountMask;
			if (diff > (SequenceCountMask / 2))
			{
				return true;
			}
			restart = diff != 0;
		}

		if (restart)
		{
			if (last_seq != UINT32_MAX || !is_clean)
				clear();
			last_seq = header->sequence;
			is_clean = false;
		}

		if (header->block_index >= uint32_t(block_count_32x32))
		{
			LOGE("block_index %u is out of bounds (>= %d).\n", header->block_index, block_count_32x32);
			return false;
		}

		if (!decode_packet(header))
			return false;
		is_clean = false;

		data += packet_size;
		size -= packet_size;
	}

	if (size != 0)
	{
		LOGE("Did not consume packet completely.\n");
		return false;
	}

	return true;
}

bool Decoder::Impl::push_spans(const Decoder::PacketSpan *spans, size_t num_spans, bool skip_padding_records)
{
	if (num_spans == 0)
		return true;
	if (!spans)
		return false;

	size_t span_idx = 0;
	size_t span_off = 0;

	auto advance_empty = [&]() -> bool {
		while (span_idx < num_spans && span_off == spans[span_idx].size)
		{
			span_idx++;
			span_off = 0;
		}
		if (span_idx < num_spans && !spans[span_idx].data)
			return false;
		return true;
	};

	auto skip_bytes = [&](size_t count) -> bool {
		while (count > 0)
		{
			if (!advance_empty() || span_idx == num_spans)
				return false;
			size_t avail = spans[span_idx].size - span_off;
			size_t take = std::min(avail, count);
			span_off += take;
			count -= take;
		}
		return true;
	};

	auto read_bytes = [&](uint8_t *dst, size_t count) -> bool {
		while (count > 0)
		{
			if (!advance_empty() || span_idx == num_spans)
				return false;
			size_t avail = spans[span_idx].size - span_off;
			size_t take = std::min(avail, count);
			memcpy(dst, static_cast<const uint8_t *>(spans[span_idx].data) + span_off, take);
			dst += take;
			span_off += take;
			count -= take;
		}
		return true;
	};

	const uint32_t *lookup_table = block_lookup.data();
	const uint32_t max_blocks = uint32_t(block_count_32x32);
	const bool packed = packed_2x2_wavelets;

	auto record_block_meta = [&](uint32_t block_index, uint32_t &offset, uint32_t word_offset) {
		decoded_blocks++;
		offset = word_offset;
		const uint32_t lookup = lookup_table[block_index];
		const uint32_t bnd = (lookup >> 24) & 3u;
		if (bnd != 0)
		{
			const uint32_t comp = (lookup >> 26) & 3u;
			const uint32_t lvl = (lookup >> 28) & 7u;
			uint32_t idx = active_hf_blocks[comp][lvl]++;
			if (packed && lvl < DecompositionLevels - 1)
				active_block_list[comp][lvl][idx] = { lookup & 0x03ffffffu, word_offset };
		}
	};

	for (;;)
	{
		if (!advance_empty())
			return false;
		if (span_idx == num_spans)
			return true;

		// Fast path: bulk-copy contiguous unique blocks and inline span-straddling payloads directly into UMA.
		if (uma.offset_ptr && uma.payload_ptr && !uma.submitted && payload_data_cpu.empty() && last_seq != UINT32_MAX)
		{
			uint32_t *offset_table = uma.offset_ptr;
			uint32_t *uma_payload = uma.payload_ptr;
			size_t written = uma.payload_written_words;
			const size_t cap = uma.payload_cap_words;
			const uint32_t cur_seq = last_seq;
			int dec_blocks = decoded_blocks;

			const uint8_t *run_src = nullptr;
			size_t run_dst_words = 0;
			size_t run_bytes = 0;

			auto flush_run = [&]() {
				if (run_bytes != 0)
				{
					memcpy(uma_payload + run_dst_words, run_src, run_bytes);
					run_bytes = 0;
				}
			};

			const uint8_t *cur = static_cast<const uint8_t *>(spans[span_idx].data) + span_off;
			size_t avail = spans[span_idx].size - span_off;
			bool truncated_error = false;

			while (avail >= sizeof(BitstreamHeader))
			{
				BitstreamHeader header;
				memcpy(&header, cur, sizeof(header));
				if (header.extended != 0 || header.sequence != cur_seq)
					break;

				const uint32_t words = header.payload_words;
				const size_t packet_size = size_t(words) * sizeof(uint32_t);
				const uint32_t block_index = header.block_index;
				if (words < sizeof(header) / sizeof(uint32_t) ||
				    block_index >= max_blocks || written + words + 4 > cap)
					break;

				if (packet_size <= avail)
				{
					uint32_t &offset = offset_table[block_index];
					if (offset == UINT32_MAX)
					{
						dec_blocks++;
						offset = uint32_t(written);
						const uint32_t lookup = lookup_table[block_index];
						const uint32_t bnd = (lookup >> 24) & 3u;
						if (bnd != 0)
						{
							const uint32_t comp = (lookup >> 26) & 3u;
							const uint32_t lvl = (lookup >> 28) & 7u;
							uint32_t idx = active_hf_blocks[comp][lvl]++;
							if (packed && lvl < DecompositionLevels - 1)
								active_block_list[comp][lvl][idx] = { lookup & 0x03ffffffu, uint32_t(written) };
						}
						if (run_bytes == 0)
						{
							run_src = cur;
							run_dst_words = written;
						}
						run_bytes += packet_size;
						written += words;
					}
					else
					{
						flush_run();
					}

					cur += packet_size;
					avail -= packet_size;
					if (avail == 0)
					{
						flush_run();
						span_idx++;
						span_off = 0;
						if (!advance_empty())
						{
							truncated_error = true;
							break;
						}
						if (span_idx == num_spans)
							break;
						cur = static_cast<const uint8_t *>(spans[span_idx].data) + span_off;
						avail = spans[span_idx].size - span_off;
					}
				}
				else
				{
					// Block payload straddles into subsequent span(s): copy directly into UMA payload
					// and continue staying inside the fast loop.
					flush_run();
					uint32_t &offset = offset_table[block_index];
					size_t rem = packet_size - avail;

					if (offset == UINT32_MAX)
					{
						uint8_t *dst = reinterpret_cast<uint8_t *>(uma_payload + written);
						memcpy(dst, cur, avail);
						dst += avail;
						span_idx++;
						span_off = 0;

						if (!read_bytes(dst, rem))
						{
							truncated_error = true;
							break;
						}

						dec_blocks++;
						offset = uint32_t(written);
						const uint32_t lookup = lookup_table[block_index];
						const uint32_t bnd = (lookup >> 24) & 3u;
						if (bnd != 0)
						{
							const uint32_t comp = (lookup >> 26) & 3u;
							const uint32_t lvl = (lookup >> 28) & 7u;
							uint32_t idx = active_hf_blocks[comp][lvl]++;
							if (packed && lvl < DecompositionLevels - 1)
								active_block_list[comp][lvl][idx] = { lookup & 0x03ffffffu, uint32_t(written) };
						}
						written += words;
					}
					else
					{
						span_idx++;
						span_off = 0;
						if (!skip_bytes(rem))
						{
							truncated_error = true;
							break;
						}
					}

					if (!advance_empty())
					{
						truncated_error = true;
						break;
					}
					if (span_idx == num_spans)
					{
						avail = 0;
						break;
					}
					cur = static_cast<const uint8_t *>(spans[span_idx].data) + span_off;
					avail = spans[span_idx].size - span_off;
				}
			}

			flush_run();
			if (span_idx < num_spans)
				span_off = spans[span_idx].size - avail;
			if (dec_blocks != decoded_blocks)
				is_clean = false;
			uma.payload_written_words = written;
			decoded_blocks = dec_blocks;

			if (truncated_error)
			{
				LOGE("Packet payload exceeds remaining span bytes.\n");
				return false;
			}
			if (span_idx == num_spans)
				return true;
		}

		// Handle a single record: padding, extended sequence header, straddling header/payload,
		// sequence transition, or non-UMA / overflow fallback.
		uint8_t hdr_bytes[sizeof(BitstreamHeader)];
		if (!read_bytes(hdr_bytes, sizeof(hdr_bytes)))
		{
			LOGE("Did not consume packet completely.\n");
			return false;
		}

		if (skip_padding_records)
		{
			uint32_t first_word;
			memcpy(&first_word, hdr_bytes, sizeof(first_word));
			if (first_word == 0xffffffffu)
			{
				uint32_t pad_words;
				memcpy(&pad_words, hdr_bytes + sizeof(uint32_t), sizeof(pad_words));
				if (size_t(pad_words) > SIZE_MAX / sizeof(uint32_t) ||
				    !skip_bytes(size_t(pad_words) * sizeof(uint32_t)))
				{
					LOGE("Padding record exceeds remaining span bytes.\n");
					return false;
				}
				continue;
			}
		}

		BitstreamHeader header;
		memcpy(&header, hdr_bytes, sizeof(header));

		if (header.extended != 0)
		{
			BitstreamSequenceHeader seq;
			memcpy(&seq, hdr_bytes, sizeof(seq));

			if (seq.chroma_resolution != int(chroma))
			{
				LOGE("Chroma resolution mismatch!\n");
				return false;
			}

			uint8_t diff = (header.sequence - last_seq) & SequenceCountMask;
			if (last_seq != UINT32_MAX && diff > (SequenceCountMask / 2))
				return true;

			if (last_seq == UINT32_MAX || diff != 0)
			{
				if (last_seq != UINT32_MAX || !is_clean)
					clear();
				last_seq = header.sequence;
				is_clean = false;
			}

			if (seq.code == BITSTREAM_EXTENDED_CODE_START_OF_FRAME)
			{
				if (seq.width_minus_1 + 1 != width || seq.height_minus_1 + 1 != height)
				{
					LOGE("Dimension mismatch in seq packet, (%d, %d) != (%d, %d)\n",
					     seq.width_minus_1 + 1, seq.height_minus_1 + 1, width, height);
					return false;
				}

				total_blocks_in_sequence = int(seq.total_blocks);
			}
			else
			{
				LOGE("Unrecognized sequence header mode %u.\n", seq.code);
				return false;
			}

			continue;
		}

		const uint32_t words = header.payload_words;
		if (words < sizeof(BitstreamHeader) / sizeof(uint32_t))
		{
			LOGE("payload_words is not large enough.\n");
			return false;
		}

		const size_t body_bytes = (size_t(words) - sizeof(BitstreamHeader) / sizeof(uint32_t)) * sizeof(uint32_t);

		bool restart;
		if (last_seq == UINT32_MAX)
		{
			restart = true;
		}
		else
		{
			uint8_t diff = (header.sequence - last_seq) & SequenceCountMask;
			if (diff > (SequenceCountMask / 2))
				return true;
			restart = diff != 0;
		}

		if (restart)
		{
			if (last_seq != UINT32_MAX || !is_clean)
				clear();
			last_seq = header.sequence;
			is_clean = false;
		}

		if (header.block_index >= max_blocks)
		{
			LOGE("block_index %u is out of bounds (>= %d).\n", header.block_index, block_count_32x32);
			return false;
		}

		uint32_t *offset_table = uma_offset_table();
		uint32_t &offset = offset_table[header.block_index];
		if (offset != UINT32_MAX)
		{
			if (!skip_bytes(body_bytes))
			{
				LOGE("Duplicate packet payload exceeds remaining span bytes.\n");
				return false;
			}
			continue;
		}

		if (uma.payload_ptr &&
		    !uma.submitted &&
		    payload_data_cpu.empty() &&
		    uma.payload_written_words + words + 4 <= uma.payload_cap_words)
		{
			uint8_t *dst = reinterpret_cast<uint8_t *>(uma.payload_ptr + uma.payload_written_words);
			memcpy(dst, hdr_bytes, sizeof(hdr_bytes));
			if (body_bytes > 0 && !read_bytes(dst + sizeof(hdr_bytes), body_bytes))
			{
				LOGE("Packet payload exceeds remaining span bytes.\n");
				return false;
			}
			record_block_meta(header.block_index, offset, uint32_t(uma.payload_written_words));
			uma.payload_written_words += words;
			is_clean = false;
		}
		else
		{
			size_t old_size = payload_data_cpu.size();
			payload_data_cpu.resize(old_size + words);
			uint8_t *dst = reinterpret_cast<uint8_t *>(payload_data_cpu.data() + old_size);
			memcpy(dst, hdr_bytes, sizeof(hdr_bytes));
			if (body_bytes > 0 && !read_bytes(dst + sizeof(hdr_bytes), body_bytes))
			{
				payload_data_cpu.resize(old_size);
				LOGE("Packet payload exceeds remaining span bytes.\n");
				return false;
			}
			record_block_meta(header.block_index, offset, uint32_t(uma.payload_written_words + old_size));
			is_clean = false;
		}
	}
}

void Decoder::Impl::init_block_meta()
{
	WaveletBuffers::init_block_meta();

	BufferCreateInfo info;
	info.domain = BufferDomain::Device;
	info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;

	info.size = block_count_32x32 * sizeof(uint32_t);
	dequant_offset_buffer = device->create_buffer(info);
	device->set_name(*dequant_offset_buffer, "meta-buffer");

	const auto &feats = device->get_device_features();
	subgroup_ballot_mask =
		feats.vk11_props.subgroupSize >= 12 &&
		(!feats.vk13_features.subgroupSizeControl ||
		 feats.vk13_props.minSubgroupSize >= 12 ||
		 feats.driver_id == VK_DRIVER_ID_MOLTENVK ||
		 device->get_gpu_properties().vendorID == VendorIDApple);

	if (packed_2x2_wavelets)
	{
		BufferCreateInfo ab_info;
		ab_info.size = std::max<VkDeviceSize>(64, VkDeviceSize(block_count_32x32) * sizeof(ActiveBlockEntry));
		ab_info.domain = BufferDomain::Device;
		ab_info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
		active_blocks_buffer = device->create_buffer(ab_info);
		if (active_blocks_buffer)
			device->set_name(*active_blocks_buffer, "active-blocks");
	}

	static_assert(NumComponents <= 4, "Component index must fit in 2 bits of packed block_lookup.");
	static_assert(DecompositionLevels <= 8, "Decomposition level must fit in 3 bits of packed block_lookup.");
	dequant_offset_buffer_cpu.resize(block_count_32x32);
	block_lookup.assign(block_count_32x32, 0u);
	for (int level = 0; level < DecompositionLevels; level++)
	{
		for (int component = 0; component < NumComponents; component++)
		{
			if (level == 0 && component != 0 && chroma == ChromaSubsampling::Chroma420)
				continue;

			int first_band = level == DecompositionLevels - 1 ? 0 : 1;
			size_t total_level_blocks = 0;
			for (int band = first_band; band < 4; band++)
			{
				auto &m = block_meta[component][level][band];
				total_level_blocks += size_t(m.block_count_32x32);
				uint32_t meta_bits = (uint32_t(band) << 24) | (uint32_t(component) << 26) | (uint32_t(level) << 28);
				int stride = std::max(1, m.block_stride_32x32);
				for (int i = 0; i < m.block_count_32x32; i++)
				{
					uint32_t bx = uint32_t(i % stride);
					uint32_t by = uint32_t(i / stride);
					block_lookup[m.block_offset_32x32 + i] =
						(bx & 0xfffu) | ((by & 0xfffu) << 12) | meta_bits;
				}
			}

			if (packed_2x2_wavelets && level < DecompositionLevels - 1)
				active_block_list[component][level].resize(total_level_blocks);
		}
	}

	payload_data_cpu.reserve(1024 * 1024);
}

bool Decoder::Impl::dequant(CommandBuffer &cmd)
{
	DequantizerPushData push = {};

	cmd.set_specialization_constant_mask(0);
	cmd.enable_subgroup_size_control(true);

	if (device->supports_subgroup_size_log2(true, 4, 7))
	{
		cmd.set_subgroup_size_log2(true, 4, 7);
	}
	else if (device->supports_subgroup_size_log2(true, 2, 7))
	{
		cmd.set_subgroup_size_log2(true, 2, 7);
	}
	else
	{
		LOGE("No compatible subgroup size config.\n");
		return false;
	}

	int storage_mode;
	if (payload_r8_image && payload_r16_image && payload_r32_image)
		storage_mode = 2;
	else if (use_readonly_texel_buffer)
		storage_mode = 1;
	else if (use_ssbo32_payload)
		storage_mode = 3;
	else
		storage_mode = 0;

	cmd.begin_region("DWT dequant");
	auto start_dequant = cmd.write_timestamp(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

	cmd.image_barrier(*wavelet_img_high_res, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
	                  VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
	                  VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
	                  VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

	if (wavelet_img_low_res)
	{
		cmd.image_barrier(*wavelet_img_low_res, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
		                  VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
		                  VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
		                  VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
	}

	if (wavelet_img_coarsest)
	{
		cmd.image_barrier(*wavelet_img_coarsest, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
		                  VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
		                  VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
		                  VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
	}

	if (uma.enabled && !uma.buffer)
		return false;

	const auto bind_payload = [&]() {
		if (payload_r8_image && payload_r16_image && payload_r32_image)
		{
			cmd.set_texture(0, 2, payload_r32_image->get_view());
			cmd.set_texture(0, 3, payload_r16_image->get_view());
			cmd.set_texture(0, 4, payload_r8_image->get_view());
		}
		else if (use_readonly_texel_buffer)
		{
			cmd.set_buffer_view(0, 2, *payload_u32_view);
			cmd.set_buffer_view(0, 3, *payload_u16_view);
			cmd.set_buffer_view(0, 4, *payload_u8_view);
		}
		else if (uma.enabled)
		{
			cmd.set_storage_buffer(0, 2, *uma.buffer, uma.payload_offset,
			                       uma.buffer->get_create_info().size - uma.payload_offset);
		}
		else
			cmd.set_storage_buffer(0, 2, *payload_data);
	};

	// De-quantize
	for (int level = 0; level < DecompositionLevels; level++)
	{
		bool is_packed = level_is_packed_2x2(level);
		cmd.set_program(shaders.wavelet_dequant[storage_mode][is_packed ? 1 : 0]);
		for (int component = 0; component < NumComponents; component++)
		{
			// Ignore top-level CbCr when doing 420 subsampling.
			if (level == 0 && component != 0 && chroma == ChromaSubsampling::Chroma420)
				continue;

			// Packed levels skip zeroing empty blocks in dequant (iDWT masks them via payload_offsets).
			uint32_t act_hf = active_hf_blocks[component][level];
			if (is_packed && act_hf == 0)
				continue;

			if (device->get_device_features().supports_debug_utils)
			{
				char label[128];
				snprintf(label, sizeof(label), "level %d - component %d", level, component);
				cmd.begin_region(label);
			}

			if (is_packed)
			{
				if (!uma.enabled && !active_blocks_buffer)
					return false;
				push.resolution.x = int32_t(get_level_width(level));
				push.resolution.y = int32_t(get_level_height(level));
				push.output_layer = 1;
				push.block_offset_32x32 = int32_t(active_block_offset[component][level]);
				push.block_stride_32x32 = block_meta[component][level][1].block_stride_32x32;
				cmd.push_constants(&push, 0, sizeof(push));

				cmd.set_storage_texture(0, 0, *component_layer_views[component][level]);
				if (uma.enabled)
					cmd.set_storage_buffer(0, 1, *uma.buffer, uma.active_blocks_offset, uma.active_blocks_size);
				else
					cmd.set_storage_buffer(0, 1, *active_blocks_buffer);
				bind_payload();
				cmd.dispatch(act_hf, 1, 1);
			}
			else
			{
				for (int band = (level == DecompositionLevels - 1 ? 0 : 1); band < 4; band++)
				{
					push.resolution.x = int32_t(get_level_width(level));
					push.resolution.y = int32_t(get_level_height(level));
					push.output_layer = band;
					push.block_offset_32x32 = block_meta[component][level][band].block_offset_32x32;
					push.block_stride_32x32 = block_meta[component][level][band].block_stride_32x32;
					cmd.push_constants(&push, 0, sizeof(push));

					cmd.set_storage_texture(0, 0, *component_layer_views[component][level]);
					if (uma.enabled)
						cmd.set_storage_buffer(0, 1, *uma.buffer, 0, uma.offset_size);
					else
						cmd.set_storage_buffer(0, 1, *dequant_offset_buffer);
					bind_payload();
					cmd.dispatch((push.resolution.x + 31) / 32, (push.resolution.y + 31) / 32, 1);
				}
			}

			cmd.end_region();
		}
	}

	cmd.barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
	            fragment_path ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
	            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);

	auto end_dequant = cmd.write_timestamp(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
	cmd.end_region();
	cmd.enable_subgroup_size_control(false);
	device->register_time_interval("GPU", std::move(start_dequant), std::move(end_dequant), "Dequant");

	return true;
}

bool Decoder::Impl::idwt_fragment(CommandBuffer &cmd, const ViewBuffers &views)
{
	const auto add_discard = [&](const Vulkan::Image *img) {
		if (img)
		{
			cmd.image_barrier(*img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL,
			                  VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0,
			                  VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
		}
	};

	const auto add_read_only = [&](const Vulkan::Image *img) {
		if (img)
		{
			cmd.image_barrier(*img, VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL,
			                  VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
			                  VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
		}
	};

	cmd.begin_barrier_batch();
	for (auto &level : fragment.levels)
	{
		for (auto &vert : level.vert)
			for (auto &comp : vert)
				add_discard(comp.get());
		for (auto &comp : level.horiz)
			add_discard(comp.get());
	}
	cmd.end_barrier_batch();

	auto start_idwt = cmd.write_timestamp(VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT);

	struct Push
	{
		float u_offset;
		float v_offset;
		float half_texel_offset_u;
		float half_texel_offset_v;
		float vp_scale;
		uint32_t pivot_size;
	} push = {};

	for (int input_level = DecompositionLevels - 1; input_level >= 0; input_level--)
	{
		int output_level = input_level - 1;

		if (device->get_device_features().supports_debug_utils)
		{
			char label[128];
			if (output_level >= 0)
				snprintf(label, sizeof(label), "Fragment iDWT level %u", output_level);
			else
				snprintf(label, sizeof(label), "Fragment iDWT final");
			cmd.begin_region(label);
		}

		Vulkan::RenderPassInfo rp_info = {};

		bool has_chroma_output = output_level >= 0 || chroma == ChromaSubsampling::Chroma444;

		Vulkan::Program *vert_prog;
		Vulkan::Program *horiz_prog;

		if (has_chroma_output)
		{
			rp_info.store_attachments = 0x3;
			rp_info.num_color_attachments = 2;
			vert_prog = device->request_program(shaders.idwt_vs, shaders.idwt_fs[1]);
			horiz_prog = device->request_program(shaders.idwt_vs, shaders.idwt_fs[2]);
		}
		else
		{
			rp_info.store_attachments = 0x1;
			rp_info.num_color_attachments = 1;
			vert_prog = device->request_program(shaders.idwt_vs, shaders.idwt_fs[0]);
			horiz_prog = vert_prog;
		}

		// Vertical passes.
		for (int vert_pass = 0; vert_pass < 2; vert_pass++)
		{
			rp_info.color_attachments[0] = &fragment.levels[input_level].vert[vert_pass][0]->get_view();
			if (has_chroma_output)
				rp_info.color_attachments[1] = &fragment.levels[input_level].vert[vert_pass][1]->get_view();

			cmd.begin_render_pass(rp_info);
			cmd.set_program(vert_prog);
			cmd.set_opaque_sprite_state();
			cmd.set_specialization_constant_mask(0x1 | 0x8);
			cmd.set_specialization_constant(0, true);

			cmd.set_texture(0, 0, *fragment.levels[input_level].decoded[0][vert_pass + 0]);
			cmd.set_texture(0, 1, *fragment.levels[input_level].decoded[0][vert_pass + 2]);
			cmd.set_sampler(0, 2, *mirror_repeat_sampler);

			if (has_chroma_output)
			{
				cmd.set_texture(0, 3, *fragment.levels[input_level].decoded[1][vert_pass + 0]);
				cmd.set_texture(0, 4, *fragment.levels[input_level].decoded[1][vert_pass + 2]);
				cmd.set_texture(0, 5, *fragment.levels[input_level].decoded[2][vert_pass + 0]);
				cmd.set_texture(0, 6, *fragment.levels[input_level].decoded[2][vert_pass + 2]);
			}

			uint32_t render_width = rp_info.color_attachments[0]->get_view_width();
			uint32_t render_height = rp_info.color_attachments[0]->get_view_height();

			// Set mirror point.
			// Work around broken Mali r38.1 compiler.
			// If it sees negative texture offsets it breaks the output for whatever reason (!?!?!?!).
			auto *input_view = fragment.levels[input_level].decoded[0][0].get();
			push.u_offset = 0.0f;
			push.v_offset = -2.0f / float(input_view->get_view_height());
			push.half_texel_offset_u = 0.5f / float(input_view->get_view_width());
			push.half_texel_offset_v = 0.5f / float(input_view->get_view_height());
			push.vp_scale = cmd.get_viewport().height;
			push.pivot_size = render_height;
			cmd.push_constants(&push, 0, sizeof(push));

			// Render top edge condition.
			cmd.set_specialization_constant(3, -1);
			cmd.set_scissor({{ 0, 0 }, { render_width, 8 }});
			cmd.draw(3);

			// Render normal path
			cmd.set_specialization_constant(3, 0);
			cmd.set_scissor({{ 0, 8 }, { render_width, render_height - 16 }});
			cmd.draw(3);

			// Render bottom edge condition
			cmd.set_specialization_constant(3, +1);
			cmd.set_scissor({{ 0, int(render_height) - 8 }, { render_width, 8 }});
			cmd.draw(3);

			cmd.end_render_pass();
		}

		cmd.begin_barrier_batch();
		for (auto &vert : fragment.levels[input_level].vert)
			for (auto &comp : vert)
				add_read_only(comp.get());
		cmd.end_barrier_batch();

		if (has_chroma_output)
		{
			rp_info.num_color_attachments = 3;
			rp_info.store_attachments = 0x7;
		}
		else
		{
			rp_info.num_color_attachments = 1;
			rp_info.store_attachments = 0x1;
		}

		for (uint32_t comp = 0; comp < rp_info.num_color_attachments; comp++)
		{
			if (output_level < 0 || (output_level == 0 && chroma == ChromaSubsampling::Chroma420 && comp != 0))
				rp_info.color_attachments[comp] = views.planes[comp];
			else
				rp_info.color_attachments[comp] = &fragment.levels[output_level].horiz[comp]->get_view();
		}

		cmd.begin_render_pass(rp_info);
		cmd.set_program(horiz_prog);
		cmd.set_opaque_sprite_state();
		cmd.set_specialization_constant_mask(0xf);
		cmd.set_specialization_constant(0, false);
		cmd.set_specialization_constant(1, output_level < 0);
		cmd.set_specialization_constant(2, output_level < 0 || (output_level == 0 && chroma == ChromaSubsampling::Chroma420));

		cmd.set_texture(0, 0, fragment.levels[input_level].vert[0][0]->get_view());
		cmd.set_texture(0, 1, fragment.levels[input_level].vert[1][0]->get_view());
		cmd.set_sampler(0, 2, *mirror_repeat_sampler);

		if (has_chroma_output)
		{
			cmd.set_texture(0, 3, fragment.levels[input_level].vert[0][1]->get_view());
			cmd.set_texture(0, 4, fragment.levels[input_level].vert[1][1]->get_view());
		}

		uint32_t aligned_render_width = aligned_width >> (output_level + 1);
		uint32_t aligned_render_height = aligned_height >> (output_level + 1);

		// Chroma output might be smaller than Y in output_level == 0 due to not using alignment.
		// This is reflected in the actual render area, which is equal to default viewport.
		auto render_width = uint32_t(cmd.get_viewport().width);
		auto render_height = uint32_t(cmd.get_viewport().height);

		// In case we're rendering to an output texture,
		// the render area might be smaller than we expect for purposes of alignment.
		// Use properly scaled viewport that we scissor away as needed.
		cmd.set_viewport({ 0, 0, float(aligned_render_width), float(aligned_render_height), 0, 1 });

		// Set mirror point.
		auto *input_view = &fragment.levels[input_level].vert[0][0]->get_view();
		push.u_offset = -2.0f / float(input_view->get_view_width());
		push.v_offset = 0.0f;
		push.half_texel_offset_u = 0.5f / float(input_view->get_view_width());
		push.half_texel_offset_v = 0.5f / float(input_view->get_view_height());
		push.vp_scale = cmd.get_viewport().width;
		push.pivot_size = aligned_render_width;
		cmd.push_constants(&push, 0, sizeof(push));

		// Render left edge condition.
		cmd.set_specialization_constant(3, -1);
		cmd.set_scissor({{ 0, 0 }, { 8, render_height }});
		cmd.draw(3);

		// Render normal condition
		cmd.set_specialization_constant(3, 0);
		cmd.set_scissor({{ 8, 0 }, { std::min<uint32_t>(render_width - 8, aligned_render_width - 16), render_height }});
		cmd.draw(3);

		uint32_t aligned_x = aligned_render_width - 8;
		if (aligned_x < render_width)
		{
			// Render right edge condition
			cmd.set_specialization_constant(3, +1);
			cmd.set_scissor({{ int(aligned_x), 0 }, { render_width - aligned_x, render_height }});
			cmd.draw(3);
		}

		cmd.end_render_pass();

		// If chroma is subsampled, we cannot render the fully padded region in one render pass due to
		// rules regarding renderArea. renderArea cannot exceed the smallest image in the render pass.
		// We cannot use subpasses either, so split the render pass, but that's mostly fine,
		// since renderArea is non-overlapping.
		if (output_level == 0 && chroma == ChromaSubsampling::Chroma420)
		{
			rp_info.num_color_attachments = 1;
			rp_info.store_attachments = 0x1;

			VkMemoryBarrier2 by_region = { VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
			by_region.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
			by_region.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
			by_region.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
			by_region.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
			VkDependencyInfo dep = { VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
			dep.memoryBarrierCount = 1;
			dep.pMemoryBarriers = &by_region;
			dep.dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;

			// Need vertical fixup (very common for 1080p).
			if (rp_info.color_attachments[1]->get_view_height() < rp_info.color_attachments[0]->get_view_height())
			{
				// Insert a simple by_region barrier to ensure we follow Vulkan rules for RW access.
				cmd.barrier(dep);

				rp_info.render_area.extent.width = rp_info.color_attachments[0]->get_view_width();
				rp_info.render_area.extent.height =
						rp_info.color_attachments[0]->get_view_height() -
						rp_info.color_attachments[1]->get_view_height();
				rp_info.render_area.offset.x = 0;
				rp_info.render_area.offset.y = rp_info.color_attachments[1]->get_view_height();

				cmd.begin_render_pass(rp_info);
				cmd.set_program(device->request_program(shaders.idwt_vs, shaders.idwt_fs[0]));
				cmd.set_opaque_sprite_state();
				cmd.set_texture(0, 0, fragment.levels[input_level].vert[0][0]->get_view());
				cmd.set_texture(0, 1, fragment.levels[input_level].vert[1][0]->get_view());
				cmd.set_sampler(0, 2, *mirror_repeat_sampler);
				cmd.set_viewport({ 0, 0, float(aligned_render_width), float(aligned_render_height), 0, 1 });
				cmd.set_specialization_constant_mask(0x8);
				cmd.push_constants(&push, 0, sizeof(push));
				cmd.set_specialization_constant(3, 1); // Always consider edge handling.
				cmd.draw(3);
				cmd.end_render_pass();
			}

			// Need horizontal fixup (very rare).
			if (rp_info.color_attachments[1]->get_view_width() < rp_info.color_attachments[0]->get_view_width())
			{
				cmd.barrier(dep);

				rp_info.render_area.extent.width =
						rp_info.color_attachments[0]->get_view_width() -
						rp_info.color_attachments[1]->get_view_width();
				rp_info.render_area.extent.height = rp_info.color_attachments[0]->get_view_height();
				rp_info.render_area.offset.x = rp_info.color_attachments[1]->get_view_width();
				rp_info.render_area.offset.y = 0;

				cmd.begin_render_pass(rp_info);
				cmd.set_program(device->request_program(shaders.idwt_vs, shaders.idwt_fs[0]));
				cmd.set_opaque_sprite_state();
				cmd.set_texture(0, 0, fragment.levels[input_level].vert[0][0]->get_view());
				cmd.set_texture(0, 1, fragment.levels[input_level].vert[1][0]->get_view());
				cmd.set_sampler(0, 2, *mirror_repeat_sampler);
				cmd.set_viewport({ 0, 0, float(aligned_render_width), float(aligned_render_height), 0, 1 });
				cmd.set_specialization_constant_mask(0x8);
				cmd.push_constants(&push, 0, sizeof(push));
				cmd.set_specialization_constant(3, 1); // Always consider edge handling.
				cmd.draw(3);
				cmd.end_render_pass();
			}
		}

		if (output_level >= 0)
		{
			cmd.begin_barrier_batch();
			for (auto &comp: fragment.levels[output_level].horiz)
				add_read_only(comp.get());
			cmd.end_barrier_batch();
		}

		cmd.end_region();
	}

	auto end_idwt = cmd.write_timestamp(VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT);
	device->register_time_interval("GPU", std::move(start_idwt), std::move(end_idwt), "iDWT fragment");

	cmd.set_specialization_constant_mask(0);

	// Avoid WAR hazard for dequantization.
	cmd.barrier(VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0);

	return true;
}

void Decoder::Impl::prewarm_packed_idwt_pipelines(CommandBuffer &cmd, int prec, float range_scale)
{
	// Precompile the fixed set of packed iDWT pipelines once so scene sparsity changes never
	// stall the decode thread mid-stream.
	const auto prewarm_stage = [&](bool final_output) {
		Program *prog = shaders.idwt[prec][1][final_output ? 0 : 1];
		if (!prog)
			return;

		cmd.set_program(prog);
		uint32_t spec_mask = (final_output ? 0x3u : 0x0u) | 0x3cu;
		cmd.set_specialization_constant_mask(spec_mask);
		if (final_output)
		{
			cmd.set_specialization_constant(0, true);
			cmd.set_specialization_constant(1, range_scale);
		}
		cmd.set_specialization_constant(4, subgroup_ballot_mask);

		for (int variant = 0; variant < 4; variant++)
		{
			cmd.set_specialization_constant(2, variant == 0);
			cmd.set_specialization_constant(3, variant >= 2);
			cmd.set_specialization_constant(5, variant == 3);
			DeferredPipelineCompile compile = {};
			cmd.extract_pipeline_state(compile);
			if (!prog->get_pipeline(compile.hash).pipeline)
				CommandBuffer::build_compute_pipeline(device, compile, CommandBuffer::CompileMode::Sync);
		}
	};

	if (!prewarmed_idwt_intermediate)
	{
		prewarm_stage(false);
		prewarmed_idwt_intermediate = true;
	}

	if (!prewarmed_idwt_final || prewarmed_range_scale != range_scale)
	{
		prewarm_stage(true);
		prewarmed_idwt_final = true;
		prewarmed_range_scale = range_scale;
	}

	cmd.set_specialization_constant_mask(0);
}

bool Decoder::Impl::idwt(CommandBuffer &cmd, const ViewBuffers &views)
{
	int prec = Configuration::get().get_precision();
	if (packed_2x2_wavelets && !(uma.enabled ? uma.buffer : dequant_offset_buffer))
		return false;

	cmd.enable_subgroup_size_control(false);

	auto start_idwt = cmd.write_timestamp(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

	struct
	{
		ivec2 resolution;
		vec2 inv_resolution;
		int32_t block_offset_32x32;
		int32_t block_stride_32x32;
		int32_t band_stride_32x32;
	} push = {};

	if (packed_2x2_wavelets)
		prewarm_packed_idwt_pipelines(cmd, prec, views.range_scale);

	for (int input_level = DecompositionLevels - 1; input_level >= 0; input_level--)
	{
		bool packed_in = level_is_packed_2x2(input_level);
		// Transposed.
		push.resolution.x = int32_t(get_level_height(input_level));
		push.resolution.y = int32_t(get_level_width(input_level));
		push.inv_resolution.x = 1.0f / float(push.resolution.x);
		push.inv_resolution.y = 1.0f / float(push.resolution.y);

		uint32_t nx = uint32_t((push.resolution.x + 15) / 16);
		uint32_t ny = uint32_t((push.resolution.y + 15) / 16);

		const auto dispatch_component = [&](int c, bool final_output, const ImageView &dst_view) {
			bool packed_out = !final_output && level_is_packed_2x2(input_level - 1);
			cmd.set_program(shaders.idwt[prec][packed_in ? 1 : 0][packed_out ? 1 : 0]);
			cmd.set_storage_texture(0, 1, dst_view);

			if (packed_in)
			{
				auto &meta = block_meta[c][input_level][1];
				push.block_offset_32x32 = meta.block_offset_32x32;
				push.block_stride_32x32 = meta.block_stride_32x32;
				push.band_stride_32x32 = meta.block_count_32x32;
				cmd.push_constants(&push, 0, sizeof(push));
				cmd.set_texture(0, 0, *component_layer_views[c][input_level]);
				if (uma.enabled)
					cmd.set_storage_buffer(0, 2, *uma.buffer, 0, uma.offset_size);
				else
					cmd.set_storage_buffer(0, 2, *dequant_offset_buffer);

				uint32_t spec_mask = (final_output ? 0x3u : 0x0u) | 0x3cu;
				cmd.set_specialization_constant_mask(spec_mask);
				if (final_output)
				{
					cmd.set_specialization_constant(0, true);
					cmd.set_specialization_constant(1, views.range_scale);
				}

				uint32_t act_hf = active_hf_blocks[c][input_level];
				uint32_t total_hf = 3u * uint32_t(meta.block_count_32x32);
				bool ll_only = act_hf == 0;
				bool mask_check = act_hf > 0 && act_hf < total_hf;
				bool dynamic_ll = mask_check && (act_hf * 3u < total_hf);
				cmd.set_specialization_constant(2, ll_only);
				cmd.set_specialization_constant(3, mask_check);
				cmd.set_specialization_constant(4, subgroup_ballot_mask);
				cmd.set_specialization_constant(5, dynamic_ll);
			}
			else
			{
				cmd.set_specialization_constant_mask(final_output ? 3 : 0);
				if (final_output)
				{
					cmd.set_specialization_constant(0, true);
					cmd.set_specialization_constant(1, views.range_scale);
				}
				cmd.push_constants(&push, 0, 16);
				cmd.set_texture(0, 0, *component_layer_views[c][input_level], *mirror_repeat_sampler);
			}

			cmd.dispatch(nx, ny, 1);
		};

		if (input_level == 0)
		{
			if (chroma == ChromaSubsampling::Chroma444)
			{
				for (int c = 0; c < NumComponents; c++)
				{
					if (device->get_device_features().supports_debug_utils)
					{
						char label[64];
						snprintf(label, sizeof(label), "iDWT final, component %u", c);
						cmd.begin_region(label);
					}
					dispatch_component(c, true, *views.planes[c]);
					cmd.end_region();
				}
			}
			else
			{
				cmd.begin_region("iDWT final");
				dispatch_component(0, true, *views.planes[0]);
				cmd.end_region();
			}
		}
		else
		{
			for (int c = 0; c < NumComponents; c++)
			{
				bool is_final_chroma = chroma == ChromaSubsampling::Chroma420 && c != 0 && input_level == 1;
				const ImageView &dst = is_final_chroma ? *views.planes[c] : *component_ll_views[c][input_level - 1];

				if (device->get_device_features().supports_debug_utils)
				{
					char label[64];
					snprintf(label, sizeof(label), "iDWT level %u, component %u", input_level - 1, c);
					cmd.begin_region(label);
				}
				dispatch_component(c, is_final_chroma, dst);
				cmd.end_region();
			}
		}

		cmd.set_specialization_constant_mask(0);
		if (input_level > 0)
		{
			cmd.barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
			            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
		}
	}

	auto end_idwt = cmd.write_timestamp(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
	device->register_time_interval("GPU", std::move(start_idwt), std::move(end_idwt), "iDWT");
	return true;
}

bool Decoder::Impl::has_pristine_bands(int bands, const uint32_t *active_block_mask, size_t word_count) const
{
	// Account for 4:2:0 where level0 will not have packets.
	// It's somewhat meaningless to ask for pristine bands all the way up to that point though.
	assert(bands < DecompositionLevels);

	// This analysis assumes that there are no "null" blocks present.
	// For the lowest frequency bands, that is vanishingly unlikely to happen,
	// and worst case we get a false positive rejection.
	// TODO: It's possible to improve this by sending the "active block mask"
	// as sideband data from encoder if need be.

	const uint32_t *offset_table = uma.offset_ptr ? uma.offset_ptr : dequant_offset_buffer_cpu.data();
	const auto block_is_missing = [&](uint32_t block_index)
	{
		if (offset_table[block_index] != UINT32_MAX)
			return false;

		uint32_t word_index = block_index / 32;

		if (!active_block_mask || word_index >= word_count)
			return true;

		// If the block wasn't expected to be active anyway, just pass it through.
		return ((active_block_mask[word_index] >> (block_index % 32)) & 1) != 0;
	};

	for (int band = 0; band < bands; band++)
	{
		for (auto &component : block_meta)
		{
			if (band == 0)
			{
				auto &meta = component[DecompositionLevels - 1][0];
				for (int i = 0; i < meta.block_count_32x32; i++)
					if (block_is_missing(meta.block_offset_32x32 + i))
						return false;
			}
			else
			{
				// If we can reconstruct the LH, HL, HH bands, we can generate the higher-resolution LL band.
				for (int high_freq_bands = 1; high_freq_bands < 4; high_freq_bands++)
				{
					auto &meta = component[DecompositionLevels - band][high_freq_bands];
					for (int i = 0; i < meta.block_count_32x32; i++)
						if (block_is_missing(meta.block_offset_32x32 + i))
							return false;
				}
			}
		}
	}

	return true;
}

bool Decoder::Impl::decode_is_ready(bool allow_partial_frame, int pristine_bands, float received_ratio,
                                    const uint32_t *active_block_mask, size_t word_count) const
{
	if (decoded_frame_for_current_sequence)
		return false;

	if (last_seq == UINT32_MAX)
		return false;

	if (decoded_blocks < total_blocks_in_sequence)
	{
		if (!allow_partial_frame)
			return false;

		if (!has_pristine_bands(pristine_bands, active_block_mask, word_count))
			return false;
		if (float(decoded_blocks) <= float(total_blocks_in_sequence) * received_ratio)
			return false;
	}

	return true;
}

bool Decoder::Impl::decode_is_ready(bool allow_partial_frame) const
{
	// At the very least, we want some LL bands to be received properly,
	// otherwise we get extreme artifacts.
	return decode_is_ready(allow_partial_frame, 2, 0.9f, nullptr, 0);
}

bool Decoder::Impl::decode(CommandBuffer &cmd, const ViewBuffers &views)
{
	is_clean = false;
	if (uma.enabled)
	{
		if (!upload_payload_uma(cmd))
			return false;
	}
	else
	{
		cmd.begin_region("Decode uploads");
		{
			upload_payload(cmd);

			memcpy(cmd.update_buffer(*dequant_offset_buffer, 0,
			                         dequant_offset_buffer_cpu.size() * sizeof(dequant_offset_buffer_cpu.front())),
			       dequant_offset_buffer_cpu.data(), dequant_offset_buffer_cpu.size() * sizeof(dequant_offset_buffer_cpu.front()));

			if (packed_2x2_wavelets && active_blocks_buffer)
			{
				uint32_t total_entries = count_active_hf_blocks();
				if (total_entries > 0)
				{
					auto *dst = static_cast<ActiveBlockEntry *>(cmd.update_buffer(*active_blocks_buffer, 0,
					                                                              VkDeviceSize(total_entries) * sizeof(ActiveBlockEntry)));
					pack_active_blocks(dst);
				}
			}

			cmd.barrier(VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
			            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
			            VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
			            (use_readonly_texel_buffer ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : 0));
		}
		cmd.end_region();
	}

	if (!dequant(cmd))
		return false;

	if (!uma.enabled)
		cmd.barrier(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 0, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);

	if (fragment_path)
	{
		if (!idwt_fragment(cmd, views))
			return false;
	}
	else
	{
		if (!idwt(cmd, views))
			return false;
	}

	decoded_frame_for_current_sequence = true;
	return true;
}

void Decoder::Impl::clear()
{
	begin_uma_write();
	uma.offset_synced_to_cpu = false;
	if (uma.offset_ptr)
		memset(uma.offset_ptr, 0xff, size_t(block_count_32x32) * sizeof(uint32_t));
	else
		memset(dequant_offset_buffer_cpu.data(), 0xff, dequant_offset_buffer_cpu.size() * sizeof(uint32_t));
	memset(active_hf_blocks, 0, sizeof(active_hf_blocks));
	memset(active_block_offset, 0, sizeof(active_block_offset));
	decoded_blocks = 0;
	last_seq = UINT32_MAX;
	decoded_frame_for_current_sequence = false;
	total_blocks_in_sequence = block_count_32x32;
	payload_data_cpu.clear();
	is_clean = true;
}

bool Decoder::device_prefers_fragment_path(Vulkan::Device &device)
{
	switch (device.get_device_features().driver_id)
	{
	// QCOM hardware struggles with compute in general and prefers fragment.
	// Turnip seems to like compute path just fine though ...
	case VK_DRIVER_ID_QUALCOMM_PROPRIETARY:
		return true;

	// Mali heavily favors texture sampling over LS heavy content.
	case VK_DRIVER_ID_ARM_PROPRIETARY:
	case VK_DRIVER_ID_MESA_PANVK:
		return true;

	default:
		return false;
	}
}

void Decoder::Impl::check_linear_texture_support()
{
	if (!use_readonly_texel_buffer)
		return;

	// Texel buffers hit LS path on at least Mali, and most likely they hit slow paths on most mobile IHVs.
	// Try to promote to linear 2D images instead if we can get away with it.
	// Texture sampling performance is what mobile IHVs tend to optimize for.
	const struct
	{
		VkFormat fmt;
		uint32_t width;
		ImageHandle *out_handle;
	} reqs[] = {
		{ VK_FORMAT_R8_UINT, 4096, &payload_r8_image },
		{ VK_FORMAT_R16_UINT, 2048, &payload_r16_image },
		{ VK_FORMAT_R32_UINT, 1024, &payload_r32_image }
	};

	// Just assume this works. Can't imagine any GPU where this wouldn't work tightly packed.

	BufferCreateInfo bufinfo;
	bufinfo.size = 4 * 1024 * 1024;
	bufinfo.usage =
			VK_BUFFER_USAGE_TRANSFER_DST_BIT |
			VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
			VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT;
	bufinfo.domain = BufferDomain::Device;
	bufinfo.allocation_requirements.alignment = 64 * 1024;
	bufinfo.allocation_requirements.size = 4 * 1024 * 1024;
	bufinfo.allocation_requirements.memoryTypeBits = UINT32_MAX;
	payload_data = device->create_buffer(bufinfo);
	device->set_name(*payload_data, "payload-data");

	const auto *alias = &payload_data->get_allocation();

	// Try to force all linear images to alias each other.
	for (auto &req : reqs)
	{
		VkImageFormatProperties2 props2 = { VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2 };
		if (device->get_image_format_properties(req.fmt, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_LINEAR,
		                                        VK_IMAGE_USAGE_SAMPLED_BIT, 0,
		                                        nullptr, &props2))
		{
			if (props2.imageFormatProperties.maxExtent.width >= req.width &&
			    props2.imageFormatProperties.maxExtent.height >= 1024)
			{
				auto info = ImageCreateInfo::immutable_2d_image(req.width, 1024, req.fmt);
				info.domain = ImageDomain::LinearHost;
				info.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
				info.num_memory_aliases = 1;
				info.layout = ImageLayout::General;
				info.memory_aliases = &alias;
				*req.out_handle = device->create_image(info);
			}
		}
	}

	if (payload_r8_image && payload_r16_image && payload_r32_image)
		LOGI("Using linear textures instead of texel buffers.\n");
}

bool Decoder::init(Vulkan::Device *device, int width, int height, ChromaSubsampling chroma_, bool fragment_path_)
{
	auto ops = device->get_device_features().vk11_props.subgroupSupportedOperations;
	constexpr VkSubgroupFeatureFlags required_features =
			VK_SUBGROUP_FEATURE_VOTE_BIT |
			VK_SUBGROUP_FEATURE_BALLOT_BIT |
			VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
			VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
			VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT |
			VK_SUBGROUP_FEATURE_BASIC_BIT;

	if ((ops & required_features) != required_features)
	{
		LOGE("There are missing subgroup features. Device supports #%x, but requires #%x.\n",
		     ops, required_features);
		return false;
	}

	// The decoder is more lenient.
	if (!device->supports_subgroup_size_log2(true, 2, 7))
	{
		LOGE("Device doesn't support basic subgroup size control.\n");
		return false;
	}

	if (!impl->init(device, width, height, chroma_, fragment_path_, !fragment_path_))
	{
		LOGE("Failed to initialize.\n");
		return false;
	}

	if (!device->get_device_features().vk12_features.storageBuffer8BitAccess &&
	    !impl->use_readonly_texel_buffer &&
	    !impl->use_ssbo32_payload)
	{
		LOGE("Device doesn't support 8-bit storage or large texel buffers.\n");
		return false;
	}

	impl->check_linear_texture_support();
	impl->init_uma_upload();

	clear();
	return true;
}

void Decoder::clear()
{
	impl->clear();
}

bool Decoder::push_packet(const void *data, size_t size)
{
	return impl->push_packet(data, size);
}

bool Decoder::push_spans(const PacketSpan *spans, size_t num_spans, bool skip_padding_records)
{
	return impl->push_spans(spans, num_spans, skip_padding_records);
}

bool Decoder::decode(Vulkan::CommandBuffer &cmd, const ViewBuffers &views)
{
	return impl->decode(cmd, views);
}

bool Decoder::decode_is_ready(bool allow_partial_frame) const
{
	return impl->decode_is_ready(allow_partial_frame);
}

bool Decoder::decode_is_ready(bool allow_partial_frame, int num_pristine_bands, float minimum_packet_ratio,
                              const uint32_t *active_block_mask, size_t word_count) const
{
	return impl->decode_is_ready(allow_partial_frame, num_pristine_bands, minimum_packet_ratio, active_block_mask, word_count);
}
}
