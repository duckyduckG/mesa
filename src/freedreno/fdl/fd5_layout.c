/*
 * Copyright © 2018 Rob Clark <robclark@freedesktop.org>
 * Copyright © 2018-2019 Google, Inc.
 * SPDX-License-Identifier: MIT
 *
 * Authors:
 *    Rob Clark <robclark@freedesktop.org>
 */

#include <stdio.h>

#include "freedreno_layout.h"

static void
fdl5_get_ubwc_blockwidth(const struct fdl_layout *layout,
                         uint32_t *blockwidth, uint32_t *blockheight)
{
   static const struct {
      uint8_t width;
      uint8_t height;
   } blocksize[] = {
      {  0, 0 },
      { 16, 4 },
      { 16, 4 },
      {  8, 4 },
      {  4, 4 },
      {  4, 2 },
      {  0, 0 },
      {  0, 0 },
   };

   unsigned num_planes = util_format_get_num_planes(layout->format);

   if (fdl6_is_r8g8_layout(layout) || (num_planes == 2 && layout->plane == 1)) {
      *blockwidth = 16;
      *blockheight = 8;
      return;
   }

   if (layout->format == PIPE_FORMAT_Y8_UNORM ||
       (num_planes == 2 && layout->plane == 0)) {
      *blockwidth = 32;
      *blockheight = 8;
      return;
   }

   uint32_t cpp = fdl_cpp_shift(layout);
   assert(cpp < ARRAY_SIZE(blocksize));
   *blockwidth = blocksize[cpp].width;
   *blockheight = blocksize[cpp].height;
}

void
fdl5_layout_image(struct fdl_layout *layout, const struct fdl_image_params *params)
{
   uint32_t ubwc_blockwidth = 0, ubwc_blockheight = 0;

   memset(layout, 0, sizeof(*layout));

   assert(params->nr_samples > 0);

   layout->width0 = params->width0;
   layout->height0 = params->height0;
   layout->depth0 = params->depth0;
   layout->mip_levels = params->mip_levels;

   layout->cpp = util_format_get_blocksize(params->format);
   layout->cpp *= params->nr_samples;
   layout->cpp_shift = ffs(layout->cpp) - 1;

   layout->format = params->format;
   layout->nr_samples = params->nr_samples;
   layout->layer_first = !params->is_3d;
   layout->is_mutable = params->is_mutable;

   layout->tile_mode = params->tile_mode;
   layout->ubwc = params->ubwc && layout->tile_mode != 0;
   layout->plane = params->plane;
   layout->base_align = layout->tile_mode ? 4096 : 64;
   layout->linear_fallback_threshold_texels = FDL_LINEAR_FALLBACK_THRESHOLD;

   if (layout->ubwc) {
      if (!util_is_power_of_two_or_zero(layout->cpp) ||
          params->depth0 > 1 || params->array_size > 1 ||
          params->mip_levels > 1) {
         layout->ubwc = false;
      } else {
         fdl5_get_ubwc_blockwidth(layout, &ubwc_blockwidth, &ubwc_blockheight);
         if (ubwc_blockwidth == 0)
            layout->ubwc = false;
      }
   }

   if (layout->ubwc && !params->force_ubwc &&
       layout->width0 < layout->linear_fallback_threshold_texels) {
      layout->ubwc = false;
      if (!util_format_is_depth_or_stencil(params->format))
         layout->tile_mode = 0;
   }

   if (layout->ubwc)
      layout->tile_all = true;

   uint32_t heightalign = layout->cpp == 1 ? 32 : 16;
   if (layout->tile_mode && fdl6_is_r8g8_layout(layout))
      heightalign = 32;

   uint32_t layers_in_level = layout->layer_first ? 1 : params->array_size;

   if (layout->tile_mode && (fdl6_is_r8g8_layout(layout) || layout->cpp == 1))
      fdl_set_pitchalign(layout, 7);
   else if (layout->cpp < 4 && layout->tile_mode)
      fdl_set_pitchalign(layout, fdl_cpp_shift(layout) + 7);
   else
      fdl_set_pitchalign(layout, fdl_cpp_shift(layout) + 6);

   uint32_t ubwc_width0 = params->width0;
   uint32_t ubwc_height0 = params->height0;
   uint32_t ubwc_tile_height_alignment = RGB_TILE_HEIGHT_ALIGNMENT;
   if (layout->ubwc) {
      if (params->mip_levels > 1) {
         ubwc_width0 = util_next_power_of_two(params->width0);
         ubwc_height0 = util_next_power_of_two(params->height0);
         ubwc_tile_height_alignment = 64;
      }
      layout->ubwc_width0 = align(DIV_ROUND_UP(ubwc_width0, ubwc_blockwidth),
                                  RGB_TILE_WIDTH_ALIGNMENT);
      ubwc_height0 = align(DIV_ROUND_UP(ubwc_height0, ubwc_blockheight),
                           ubwc_tile_height_alignment);
   }

   for (uint32_t level = 0; level < params->mip_levels; level++) {
      uint32_t depth = u_minify(params->depth0, level);
      struct fdl_slice *slice = &layout->slices[level];
      struct fdl_slice *ubwc_slice = &layout->ubwc_slices[level];
      uint32_t tile_mode = fdl_tile_mode(layout, level);
      uint32_t pitch = fdl_pitch(layout, level);
      uint32_t nblocksy =
         util_format_get_nblocksy(params->format, u_minify(params->height0, level));

      if (tile_mode) {
         nblocksy = align(nblocksy, heightalign);
      } else {
         if (level == params->mip_levels - 1)
            nblocksy = align(nblocksy, 32);
      }

      slice->offset = layout->size;

      if (params->is_3d) {
         if (level <= 1 || layout->slices[level - 1].size0 > 0xf000) {
            slice->size0 = align(nblocksy * pitch, 4096);
         } else {
            slice->size0 = layout->slices[level - 1].size0;
         }
      } else {
         slice->size0 = nblocksy * pitch;
      }

      layout->size += slice->size0 * depth * layers_in_level;

      if (layout->ubwc && tile_mode) {
         layout->size = align64(layout->size, 4096);
         uint32_t meta_pitch = fdl_ubwc_pitch(layout, level);
         uint32_t meta_height =
            align(u_minify(ubwc_height0, level), ubwc_tile_height_alignment);
         ubwc_slice->size0 =
            align(meta_pitch * meta_height, UBWC_PLANE_SIZE_ALIGNMENT);
         ubwc_slice->offset = layout->ubwc_layer_size;
         layout->ubwc_layer_size += ubwc_slice->size0;
      }
   }

   if (layout->layer_first) {
      layout->layer_size = align64(layout->size, 4096);
      layout->size = layout->layer_size * params->array_size;
   }

   if (layout->ubwc) {
      for (uint32_t level = 0; level < params->mip_levels; level++) {
         layout->slices[level].offset +=
            layout->ubwc_layer_size * params->array_size * params->depth0;
      }
      layout->size += layout->ubwc_layer_size * params->array_size * params->depth0;
   }
}
