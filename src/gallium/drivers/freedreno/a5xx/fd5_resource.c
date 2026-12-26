/*
 * Copyright © 2018 Rob Clark <robclark@freedesktop.org>
 * SPDX-License-Identifier: MIT
 *
 * Authors:
 *    Rob Clark <robclark@freedesktop.org>
 */

#include <string.h>

#include "drm-uapi/drm_fourcc.h"

#include "fd5_resource.h"
#include "fd5_blitter.h"
#include "fd5_hw.h"

static bool
fd5_ok_ubwc_format(enum pipe_format fmt)
{
   switch (fmt) {
   case PIPE_FORMAT_R8G8B8A8_UNORM:
   case PIPE_FORMAT_R8G8B8X8_UNORM:
   case PIPE_FORMAT_B8G8R8A8_UNORM:
   case PIPE_FORMAT_B8G8R8X8_UNORM:
   case PIPE_FORMAT_A8B8G8R8_UNORM:
   case PIPE_FORMAT_X8B8G8R8_UNORM:
   case PIPE_FORMAT_A8R8G8B8_UNORM:
   case PIPE_FORMAT_X8R8G8B8_UNORM:
   case PIPE_FORMAT_R8G8B8A8_SRGB:
   case PIPE_FORMAT_R8G8B8X8_SRGB:
   case PIPE_FORMAT_B8G8R8A8_SRGB:
   case PIPE_FORMAT_B8G8R8X8_SRGB:
   case PIPE_FORMAT_A8B8G8R8_SRGB:
   case PIPE_FORMAT_X8B8G8R8_SRGB:
   case PIPE_FORMAT_A8R8G8B8_SRGB:
   case PIPE_FORMAT_X8R8G8B8_SRGB:
   case PIPE_FORMAT_R5G6B5_UNORM:
   case PIPE_FORMAT_B5G6R5_UNORM:
      return true;
   default:
      return false;
   }
}

bool
fd5_can_do_ubwc(const struct pipe_resource *tmpl)
{
   if (FD_DBG(NOUBWC))
      return false;

   if (tmpl->target != PIPE_TEXTURE_2D && tmpl->target != PIPE_TEXTURE_RECT)
      return false;

   /* A5xx storage image writes (STIB) only support linear layout. */
   if (tmpl->bind & PIPE_BIND_SHADER_IMAGE)
      return false;

   if (tmpl->nr_samples > 1 || tmpl->depth0 > 1 ||
       tmpl->array_size > 1 || tmpl->last_level > 0)
      return false;

   return fd5_ok_ubwc_format(tmpl->format);
}

static void
setup_lrz(struct fd_resource *rsc)
{
   struct fd_screen *screen = fd_screen(rsc->b.b.screen);
   fdl5_lrz_layout_init(&rsc->lrz_layout, rsc->b.b.width0, rsc->b.b.height0,
                        rsc->b.b.nr_samples);
   rsc->lrz = fd_bo_new(screen->dev, rsc->lrz_layout.lrz_total_size,
                        FD_BO_NOMAP, "lrz");
}

uint32_t
fd5_layout_resource(struct fd_resource *rsc, enum fd_layout_type type)
{
   struct pipe_resource *prsc = &rsc->b.b;
   bool ubwc = false;
   unsigned tile_mode = 0;

   if (FD_DBG(LRZ) && has_depth(prsc->format) && !is_z32(prsc->format))
      setup_lrz(rsc);

   if (type == FD_LAYOUT_UBWC && fd5_can_do_ubwc(prsc)) {
      ubwc = true;
      tile_mode = TILE5_3;
   } else if (type >= FD_LAYOUT_TILED) {
      tile_mode = fd5_tile_mode(prsc);
   }

   struct fdl_image_params params = fd_image_params(prsc, ubwc, tile_mode, 0);

   fdl5_layout_image(&rsc->layout, &params);

   return rsc->layout.size;
}

bool
fd5_layout_resource_for_handle(struct fd_resource *rsc,
                               struct winsys_handle *handle)
{
   struct pipe_resource *prsc = &rsc->b.b;
   uint64_t modifier = handle->modifier;

   if (modifier == DRM_FORMAT_MOD_INVALID) {
      struct fdl_metadata metadata;
      if (!fd_bo_get_metadata(rsc->bo, &metadata, sizeof(metadata)))
         modifier = metadata.modifier;
   }

   bool ubwc = false;
   unsigned tile_mode = TILE5_LINEAR;

   switch (modifier) {
   case DRM_FORMAT_MOD_QCOM_COMPRESSED:
      if (!fd5_ok_ubwc_format(prsc->format))
         return false;
      ubwc = true;
      tile_mode = TILE5_3;
      break;
   case DRM_FORMAT_MOD_QCOM_TILED3:
      tile_mode = fd5_tile_mode(prsc);
      if (tile_mode != TILE5_3)
         return false;
      break;
   case DRM_FORMAT_MOD_LINEAR:
   case DRM_FORMAT_MOD_INVALID:
      break;
   default:
      return false;
   }

   struct fdl_image_params params = fd_image_params(prsc, ubwc, tile_mode,
                                                    handle->plane);
   params.force_ubwc = ubwc;

   fdl5_layout_image(&rsc->layout, &params);

   if (ubwc && !rsc->layout.ubwc)
      return false;

   if (modifier == DRM_FORMAT_MOD_LINEAR ||
       modifier == DRM_FORMAT_MOD_INVALID) {
      if (handle->stride) {
         uint32_t min_pitch = fdl_pitch(&rsc->layout, 0);
         if (handle->stride < min_pitch)
            return false;
         rsc->layout.pitch0 = handle->stride;
         rsc->layout.slices[0].size0 =
            util_format_get_nblocksy(prsc->format, prsc->height0) *
            handle->stride;
         rsc->layout.layer_size = align64(rsc->layout.slices[0].size0, 4096);
         rsc->layout.size = rsc->layout.layer_size * prsc->array_size;
      }
      if (handle->offset) {
         rsc->layout.slices[0].offset = handle->offset;
         rsc->layout.size += handle->offset;
      }
   }

   if (rsc->layout.size > fd_bo_size(rsc->bo)) {
      if (FD_DBG(LAYOUT))
         mesa_loge("invalid size (%" PRIu64 " vs %u) for: %" PRSC_FMT,
                   rsc->layout.size, fd_bo_size(rsc->bo), PRSC_ARGS(prsc));
      return false;
   }

   return true;
}

bool
fd5_is_format_supported(struct pipe_screen *pscreen,
                        enum pipe_format fmt,
                        uint64_t modifier)
{
   switch (modifier) {
   case DRM_FORMAT_MOD_LINEAR:
      return true;
   case DRM_FORMAT_MOD_QCOM_COMPRESSED:
      return !FD_DBG(NOUBWC) && fd5_ok_ubwc_format(fmt);
   default:
      return false;
   }
}

void
fd5_clear_ubwc(struct fd_batch *batch, struct fd_resource *rsc)
{
   uint32_t size = rsc->layout.slices[0].offset;
   if (!size)
      return;

   fd_bo_cpu_prep(rsc->bo, batch->ctx->pipe, FD_BO_PREP_WRITE);
   uint8_t *map = fd_bo_map(rsc->bo);
   if (map)
      memset(map, 0, size);
}

void
fd5_validate_format(struct fd_context *ctx, struct fd_resource *rsc,
                    enum pipe_format format)
{
   tc_assert_driver_thread(ctx->tc);

   if (!rsc->layout.ubwc || rsc->b.b.format == format)
      return;

   if (fd5_ok_ubwc_format(format))
      return;

   fd_resource_uncompress(ctx, rsc, true);
}
