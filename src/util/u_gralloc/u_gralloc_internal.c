/*
 * Mesa 3-D graphics library
 *
 * Copyright © 2021, Google Inc.
 * Copyright (C) 2023 Roman Stratiienko (r.stratiienko@gmail.com)
 * SPDX-License-Identifier: MIT
 */

#include "u_gralloc_internal.h"

#include <hardware/gralloc.h>
#include <errno.h>

#include "drm-uapi/drm_fourcc.h"
#include "util/log.h"

enum chroma_order {
   YCbCr,
   YCrCb,
};

struct droid_yuv_format {
   /* Lookup keys */
   int native;                     /* HAL_PIXEL_FORMAT_ */
   enum chroma_order chroma_order; /* chroma order is {Cb, Cr} or {Cr, Cb} */
   int chroma_step; /* Distance in bytes between subsequent chroma pixels. */

   /* Result */
   int fourcc; /* DRM_FORMAT_ */
};

/* Qualcomm / Android vendor YUV HAL pixel formats not always in NDK headers */
#ifndef HAL_PIXEL_FORMAT_YCBCR_P010
#define HAL_PIXEL_FORMAT_YCBCR_P010 0x36
#endif
#ifndef HAL_PIXEL_FORMAT_NV12_HEIF
#define HAL_PIXEL_FORMAT_NV12_HEIF 0x00000116
#endif
#ifndef HAL_PIXEL_FORMAT_YCbCr_420_SP_VENUS
#define HAL_PIXEL_FORMAT_YCbCr_420_SP_VENUS 0x7FA30C04
#endif
#ifndef HAL_PIXEL_FORMAT_YCbCr_420_SP_VENUS_UBWC
#define HAL_PIXEL_FORMAT_YCbCr_420_SP_VENUS_UBWC 0x7FA30C06
#endif

#ifndef HAL_PIXEL_FORMAT_YCbCr_420_TP10_UBWC
#define HAL_PIXEL_FORMAT_YCbCr_420_TP10_UBWC 0x7FA30C09
#endif
#ifndef HAL_PIXEL_FORMAT_YCbCr_420_P010_UBWC
#define HAL_PIXEL_FORMAT_YCbCr_420_P010_UBWC 0x124
#endif
#ifndef HAL_PIXEL_FORMAT_YCbCr_420_P010_VENUS
#define HAL_PIXEL_FORMAT_YCbCr_420_P010_VENUS 0x7FA30C0A
#endif
#ifndef HAL_PIXEL_FORMAT_NV12_ENCODEABLE
#define HAL_PIXEL_FORMAT_NV12_ENCODEABLE 0x102
#endif
#ifndef HAL_PIXEL_FORMAT_YCbCr_420_SP
#define HAL_PIXEL_FORMAT_YCbCr_420_SP 0x109
#endif
#ifndef HAL_PIXEL_FORMAT_YCrCb_420_SP_ADRENO
#define HAL_PIXEL_FORMAT_YCrCb_420_SP_ADRENO 0x7FA30C01
#endif
#ifndef HAL_PIXEL_FORMAT_NV21_ENCODEABLE
#define HAL_PIXEL_FORMAT_NV21_ENCODEABLE 0x7FA30C00
#endif
#ifndef HAL_PIXEL_FORMAT_NV21_ZSL
#define HAL_PIXEL_FORMAT_NV21_ZSL 0x113
#endif
#ifndef HAL_PIXEL_FORMAT_YCrCb_420_SP_VENUS
#define HAL_PIXEL_FORMAT_YCrCb_420_SP_VENUS 0x114
#endif
#ifndef HAL_PIXEL_FORMAT_R_8
#define HAL_PIXEL_FORMAT_R_8 0x10D
#endif
#ifndef HAL_PIXEL_FORMAT_RG_88
#define HAL_PIXEL_FORMAT_RG_88 0x10E
#endif
#ifndef HAL_PIXEL_FORMAT_BGRX_8888
#define HAL_PIXEL_FORMAT_BGRX_8888 0x112
#endif
#ifndef HAL_PIXEL_FORMAT_RGBX_1010102
#define HAL_PIXEL_FORMAT_RGBX_1010102 0x118
#endif
#ifndef HAL_PIXEL_FORMAT_BGRA_1010102
#define HAL_PIXEL_FORMAT_BGRA_1010102 0x11A
#endif
#ifndef HAL_PIXEL_FORMAT_Y8
#define HAL_PIXEL_FORMAT_Y8 0x20203859
#endif
#ifndef HAL_PIXEL_FORMAT_R8_UNORM
#define HAL_PIXEL_FORMAT_R8_UNORM 0x38
#endif
#ifndef HAL_PIXEL_FORMAT_R16_UINT
#define HAL_PIXEL_FORMAT_R16_UINT 0x39
#endif
#ifndef HAL_PIXEL_FORMAT_R16G16_UINT
#define HAL_PIXEL_FORMAT_R16G16_UINT 0x3A
#endif
#ifndef HAL_PIXEL_FORMAT_RGBA_5551
#define HAL_PIXEL_FORMAT_RGBA_5551 6
#endif
#ifndef HAL_PIXEL_FORMAT_RGBA_4444
#define HAL_PIXEL_FORMAT_RGBA_4444 7
#endif
#ifndef HAL_PIXEL_FORMAT_YCbCr_422_SP
#define HAL_PIXEL_FORMAT_YCbCr_422_SP 0x10
#endif
#ifndef HAL_PIXEL_FORMAT_YCbCr_422_I
#define HAL_PIXEL_FORMAT_YCbCr_422_I 0x14
#endif
#ifndef HAL_PIXEL_FORMAT_BGR_888
#define HAL_PIXEL_FORMAT_BGR_888 0x111
#endif
#ifndef HAL_PIXEL_FORMAT_BGR_565
#define HAL_PIXEL_FORMAT_BGR_565 0x11B
#endif
#ifndef HAL_PIXEL_FORMAT_CbYCrY_422_I
#define HAL_PIXEL_FORMAT_CbYCrY_422_I 0x120
#endif
#ifndef HAL_PIXEL_FORMAT_YCbCr_420_P
#define HAL_PIXEL_FORMAT_YCbCr_420_P 0x10B
#endif
#ifndef HAL_PIXEL_FORMAT_YCbCr_422_I_8BIT
#define HAL_PIXEL_FORMAT_YCbCr_422_I_8BIT 0x115
#endif

/* The following table is used to look up a DRI image FourCC based
 * on native format and information contained in android_ycbcr struct. */
static const struct droid_yuv_format droid_yuv_formats[] = {
   /* Native format, YCrCb, Chroma step, DRI image FourCC */
   {HAL_PIXEL_FORMAT_YCbCr_420_888, YCbCr, 2, DRM_FORMAT_NV12},
   {HAL_PIXEL_FORMAT_YCbCr_420_888, YCrCb, 2, DRM_FORMAT_NV21},
   {HAL_PIXEL_FORMAT_YCbCr_420_888, YCbCr, 1, DRM_FORMAT_YUV420},
   {HAL_PIXEL_FORMAT_YCbCr_420_888, YCrCb, 1, DRM_FORMAT_YVU420},
   {HAL_PIXEL_FORMAT_YV12, YCrCb, 1, DRM_FORMAT_YVU420},
   {HAL_PIXEL_FORMAT_YCbCr_420_SP_VENUS, YCbCr, 2, DRM_FORMAT_NV12},
   {HAL_PIXEL_FORMAT_YCbCr_420_SP_VENUS_UBWC, YCbCr, 2, DRM_FORMAT_NV12},
   {HAL_PIXEL_FORMAT_NV12_ENCODEABLE, YCbCr, 2, DRM_FORMAT_NV12},
   {HAL_PIXEL_FORMAT_YCbCr_420_SP, YCbCr, 2, DRM_FORMAT_NV12},
   {HAL_PIXEL_FORMAT_NV12_HEIF, YCbCr, 2, DRM_FORMAT_NV12},
   {HAL_PIXEL_FORMAT_YCrCb_420_SP, YCrCb, 2, DRM_FORMAT_NV21},
   {HAL_PIXEL_FORMAT_YCrCb_420_SP, YCbCr, 2, DRM_FORMAT_NV21},
   {HAL_PIXEL_FORMAT_NV21_ZSL, YCrCb, 2, DRM_FORMAT_NV21},
   {HAL_PIXEL_FORMAT_NV21_ZSL, YCbCr, 2, DRM_FORMAT_NV21},
   {HAL_PIXEL_FORMAT_YCrCb_420_SP_VENUS, YCrCb, 2, DRM_FORMAT_NV21},
   {HAL_PIXEL_FORMAT_YCrCb_420_SP_VENUS, YCbCr, 2, DRM_FORMAT_NV21},
   {HAL_PIXEL_FORMAT_YCrCb_420_SP_ADRENO, YCrCb, 2, DRM_FORMAT_NV21},
   {HAL_PIXEL_FORMAT_YCrCb_420_SP_ADRENO, YCbCr, 2, DRM_FORMAT_NV21},
   {HAL_PIXEL_FORMAT_NV21_ENCODEABLE, YCrCb, 2, DRM_FORMAT_NV21},
   {HAL_PIXEL_FORMAT_NV21_ENCODEABLE, YCbCr, 2, DRM_FORMAT_NV21},
   {HAL_PIXEL_FORMAT_YCBCR_P010, YCbCr, 4, DRM_FORMAT_P010},
   {HAL_PIXEL_FORMAT_YCbCr_420_P010_UBWC, YCbCr, 4, DRM_FORMAT_P010},
   {HAL_PIXEL_FORMAT_YCbCr_420_P010_VENUS, YCbCr, 4, DRM_FORMAT_P010},
   /* QCOM TP10 UBWC: 10-bit packed 3 pixels in 4 bytes (chroma_step=3). */
   {HAL_PIXEL_FORMAT_YCbCr_420_TP10_UBWC, YCbCr, 3, DRM_FORMAT_NV15},
   {HAL_PIXEL_FORMAT_YCbCr_422_SP, YCbCr, 2, DRM_FORMAT_NV16},
   {HAL_PIXEL_FORMAT_YCbCr_422_I, YCbCr, 2, DRM_FORMAT_YUYV},
   {HAL_PIXEL_FORMAT_YCbCr_422_I, YCbCr, 1, DRM_FORMAT_YUYV},
   {HAL_PIXEL_FORMAT_CbYCrY_422_I, YCbCr, 2, DRM_FORMAT_UYVY},
   {HAL_PIXEL_FORMAT_CbYCrY_422_I, YCbCr, 1, DRM_FORMAT_UYVY},
   {HAL_PIXEL_FORMAT_YCbCr_420_P, YCbCr, 1, DRM_FORMAT_YUV420},
   {HAL_PIXEL_FORMAT_YCbCr_422_I_8BIT, YCbCr, 2, DRM_FORMAT_YUYV},
   {HAL_PIXEL_FORMAT_YCbCr_422_I_8BIT, YCbCr, 1, DRM_FORMAT_YUYV},
   /* HACK: See droid_create_image_from_prime_fds() and
    * https://issuetracker.google.com/32077885. */
   {HAL_PIXEL_FORMAT_IMPLEMENTATION_DEFINED, YCbCr, 2, DRM_FORMAT_NV12},
   {HAL_PIXEL_FORMAT_IMPLEMENTATION_DEFINED, YCbCr, 1, DRM_FORMAT_YUV420},
   {HAL_PIXEL_FORMAT_IMPLEMENTATION_DEFINED, YCrCb, 1, DRM_FORMAT_YVU420},
   {HAL_PIXEL_FORMAT_IMPLEMENTATION_DEFINED, YCrCb, 1, DRM_FORMAT_AYUV},
   {HAL_PIXEL_FORMAT_IMPLEMENTATION_DEFINED, YCrCb, 1, DRM_FORMAT_XYUV8888},
};

static int
get_fourcc_yuv(int native, enum chroma_order chroma_order, int chroma_step)
{
   for (int i = 0; i < ARRAY_SIZE(droid_yuv_formats); ++i)
      if (droid_yuv_formats[i].native == native &&
          droid_yuv_formats[i].chroma_order == chroma_order &&
          droid_yuv_formats[i].chroma_step == chroma_step)
         return droid_yuv_formats[i].fourcc;

   return -1;
}

bool
is_hal_format_yuv(int native)
{
   for (int i = 0; i < ARRAY_SIZE(droid_yuv_formats); ++i)
      if (droid_yuv_formats[i].native == native)
         return true;

   return false;
}

int
get_hal_format_bpp(int native)
{
   int bpp;

   switch (native) {
   case HAL_PIXEL_FORMAT_RGBA_FP16:
   case HAL_PIXEL_FORMAT_DEPTH_32F_STENCIL_8:
      bpp = 8;
      break;
   case HAL_PIXEL_FORMAT_RGBA_8888:
   case HAL_PIXEL_FORMAT_IMPLEMENTATION_DEFINED:
      /*
       * HACK: Hardcode this to RGBX_8888 as per cros_gralloc hack.
       * TODO: Remove this once https://issuetracker.google.com/32077885 is
       * fixed.
       */
   case HAL_PIXEL_FORMAT_RGBX_8888:
   case HAL_PIXEL_FORMAT_BGRA_8888:
   case HAL_PIXEL_FORMAT_BGRX_8888:
   case HAL_PIXEL_FORMAT_RGBA_1010102:
   case HAL_PIXEL_FORMAT_RGBX_1010102:
   case HAL_PIXEL_FORMAT_BGRA_1010102:
   case HAL_PIXEL_FORMAT_R16G16_UINT:
   case HAL_PIXEL_FORMAT_DEPTH_24:
   case HAL_PIXEL_FORMAT_DEPTH_24_STENCIL_8:
   case HAL_PIXEL_FORMAT_DEPTH_32F:
      bpp = 4;
      break;
   case HAL_PIXEL_FORMAT_RGB_888:
   case HAL_PIXEL_FORMAT_BGR_888:
      bpp = 3;
      break;
   case HAL_PIXEL_FORMAT_RGB_565:
   case HAL_PIXEL_FORMAT_BGR_565:
   case HAL_PIXEL_FORMAT_RGBA_5551:
   case HAL_PIXEL_FORMAT_RGBA_4444:
   case HAL_PIXEL_FORMAT_RG_88:
   case HAL_PIXEL_FORMAT_R16_UINT:
   case HAL_PIXEL_FORMAT_DEPTH_16:
      bpp = 2;
      break;
   case HAL_PIXEL_FORMAT_R_8:
   case HAL_PIXEL_FORMAT_Y8:
   case HAL_PIXEL_FORMAT_R8_UNORM:
   case HAL_PIXEL_FORMAT_STENCIL_8:
      bpp = 1;
      break;
   default:
      bpp = 0;
      break;
   }

   return bpp;
}

int
get_fourcc_from_hal_format(int native)
{
   switch (native) {
   case HAL_PIXEL_FORMAT_RGB_565:
      return DRM_FORMAT_RGB565;
   case HAL_PIXEL_FORMAT_BGR_565:
      return DRM_FORMAT_BGR565;
   case HAL_PIXEL_FORMAT_RGBA_5551:
      return DRM_FORMAT_ABGR1555;
   case HAL_PIXEL_FORMAT_RGBA_4444:
      return DRM_FORMAT_ABGR4444;
   case HAL_PIXEL_FORMAT_RGB_888:
      return DRM_FORMAT_BGR888;
   case HAL_PIXEL_FORMAT_BGR_888:
      return DRM_FORMAT_RGB888;
   case HAL_PIXEL_FORMAT_BGRA_8888:
      return DRM_FORMAT_ARGB8888;
   case HAL_PIXEL_FORMAT_RGBA_8888:
      return DRM_FORMAT_ABGR8888;
   case HAL_PIXEL_FORMAT_IMPLEMENTATION_DEFINED:
      /*
       * HACK: Hardcode this to RGBX_8888 as per cros_gralloc hack.
       * TODO: Remove this once https://issuetracker.google.com/32077885 is
       * fixed.
       */
   case HAL_PIXEL_FORMAT_RGBX_8888:
      return DRM_FORMAT_XBGR8888;
   case HAL_PIXEL_FORMAT_BGRX_8888:
      return DRM_FORMAT_XRGB8888;
   case HAL_PIXEL_FORMAT_RGBA_FP16:
      return DRM_FORMAT_ABGR16161616F;
   case HAL_PIXEL_FORMAT_RGBA_1010102:
      return DRM_FORMAT_ABGR2101010;
   case HAL_PIXEL_FORMAT_RGBX_1010102:
      return DRM_FORMAT_XBGR2101010;
   case HAL_PIXEL_FORMAT_BGRA_1010102:
      return DRM_FORMAT_ARGB2101010;
   case HAL_PIXEL_FORMAT_R_8:
   case HAL_PIXEL_FORMAT_Y8:
   case HAL_PIXEL_FORMAT_R8_UNORM:
      return DRM_FORMAT_R8;
   case HAL_PIXEL_FORMAT_RG_88:
      return DRM_FORMAT_RG88;
   case HAL_PIXEL_FORMAT_R16_UINT:
      return DRM_FORMAT_R16;
   case HAL_PIXEL_FORMAT_R16G16_UINT:
      return DRM_FORMAT_RG1616;
   /* DRM has no fourcc for depth/stencil; map to size-equivalent single/
    * dual-channel placeholders so AHB import flows can proceed.  Drivers
    * resolve the real format from the VkImage create info, not from this
    * value.
    */
   case HAL_PIXEL_FORMAT_STENCIL_8:
      return DRM_FORMAT_R8;
   case HAL_PIXEL_FORMAT_DEPTH_16:
      return DRM_FORMAT_R16;
   case HAL_PIXEL_FORMAT_DEPTH_24:
   case HAL_PIXEL_FORMAT_DEPTH_24_STENCIL_8:
   case HAL_PIXEL_FORMAT_DEPTH_32F:
      return DRM_FORMAT_RG1616;
   case HAL_PIXEL_FORMAT_DEPTH_32F_STENCIL_8:
      return DRM_FORMAT_ABGR16161616F;
   default:
      mesa_logw("unsupported native buffer format 0x%x", native);
   }
   return -1;
}

/* Fill the bufferinfo structure using the information from the
 * android_ycbcr struct. fds[] are not filled by this function.
 */
int
bufferinfo_from_ycbcr(const struct android_ycbcr *ycbcr,
                      struct u_gralloc_buffer_handle *hnd,
                      struct u_gralloc_buffer_basic_info *out)
{
   enum chroma_order chroma_order =
      ((size_t)ycbcr->cr < (size_t)ycbcr->cb) ? YCrCb : YCbCr;

   /* .chroma_step is the byte distance between the same chroma channel
    * values of subsequent pixels, assumed to be the same for Cb and Cr. */
   int drm_fourcc =
      get_fourcc_yuv(hnd->hal_format, chroma_order, ycbcr->chroma_step);

   if (drm_fourcc == -1) {
      mesa_logw("unsupported YUV format, native = %x, chroma_order = %s, "
                "chroma_step = %zu",
                hnd->hal_format, chroma_order == YCbCr ? "YCbCr" : "YCrCb",
                ycbcr->chroma_step);
      return -EINVAL;
   }

   out->drm_fourcc = drm_fourcc;

   switch (drm_fourcc) {
   case DRM_FORMAT_NV12:
   case DRM_FORMAT_NV21:
   case DRM_FORMAT_NV16:
   case DRM_FORMAT_P010:
   case DRM_FORMAT_NV15:
      out->num_planes = 2;
      break;
   case DRM_FORMAT_AYUV:
   case DRM_FORMAT_XYUV8888:
   case DRM_FORMAT_YUYV:
   case DRM_FORMAT_UYVY:
      out->num_planes = 1;
      break;
   default:
      out->num_planes = ycbcr->chroma_step == 2 ? 2 : 3;
      break;
   }
   /* When lock_ycbcr's usage argument contains no SW_READ/WRITE flags
    * it will return the .y/.cb/.cr pointers based on a NULL pointer,
    * so they can be interpreted as offsets. */
   out->offsets[0] = (size_t)ycbcr->y;
   /* We assume here that all the planes are located in one DMA-buf. */
   if (chroma_order == YCrCb) {
      out->offsets[1] = (size_t)ycbcr->cr;
      out->offsets[2] = (size_t)ycbcr->cb;
   } else {
      out->offsets[1] = (size_t)ycbcr->cb;
      out->offsets[2] = (size_t)ycbcr->cr;
   }

   /* .ystride is the line length (in bytes) of the Y plane,
    * .cstride is the line length (in bytes) of any of the remaining
    * Cb/Cr/CbCr planes, assumed to be the same for Cb and Cr for fully
    * planar formats. */
   out->strides[0] = ycbcr->ystride;
   out->strides[1] = out->strides[2] = ycbcr->cstride;

   return 0;
}
