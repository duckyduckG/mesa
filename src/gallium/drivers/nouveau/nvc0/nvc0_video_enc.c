/*
 * Kepler GK104/GK106/GK107 MSENC (0x90b7) H.264 VA-API hardware encoder
 *
 * SPDX-License-Identifier: MIT
 */

#include <math.h>
#include <sched.h>
#include <unistd.h>

#include "nvc0/nvc0_video.h"
#include "nv50/nv50_transfer.h"
#include "nouveau_buffer.h"
#include "util/u_dynarray.h"
#include "util/u_inlines.h"
#include "util/u_memory.h"
#include "util/u_surface.h"
#include "util/u_video.h"

#include "nvidia/video/nvenc_drv.h"

#ifndef NOUVEAU_FIFO_ENGINE_MSENC
#define NOUVEAU_FIFO_ENGINE_MSENC 0x400
#endif

#ifndef GK104_MSENC
#define GK104_MSENC 0x000090b7
#endif

#define NVC0_ENC_ALIGN256(x) (((x) + 255u) & ~255u)
#define NVC0_ENC_MAX_HDR_BYTES 4096

#define NVC0_ENC_SLOTS 4

struct nvc0_enc_feedback {
   struct pipe_resource *destination;
   uint32_t fence_seq;
   uint32_t slot;
   bool is_rc;
   bool is_cbr;
   int rc_min_qp;
   int rc_max_qp;
   double target_bpf;
   double vbv_size;
   uint32_t hdr_bytes;
   uint8_t hdr_data[NVC0_ENC_MAX_HDR_BYTES];
};

struct nvc0_encoder {
   struct pipe_video_codec base;
   struct pipe_context *context;
   struct nouveau_client *client;
   struct nouveau_object *channel;
   struct nouveau_pushbuf *push;
   struct nouveau_bufctx *bctx;
   struct nouveau_object *msenc;

   uint32_t width;
   uint32_t height;
   uint32_t pitch;
   uint32_t luma_size;
   uint32_t chroma_size;
   uint32_t surface_size;
   uint32_t bitstream_size;
   uint32_t hist_size;

   struct nouveau_bo *setup_bo[NVC0_ENC_SLOTS];
   struct nouveau_bo *status_bo[NVC0_ENC_SLOTS];
   struct nouveau_bo *bs_bo[NVC0_ENC_SLOTS];
   struct nouveau_bo *input_bo[NVC0_ENC_SLOTS];
   struct nouveau_bo *staging_bo;
   uint32_t slot_fence[NVC0_ENC_SLOTS];
   struct nouveau_bo *hist_bo;
   struct nouveau_bo *recon_bo[2];
   struct nouveau_bo *coloc_bo[2];
   struct nouveau_bo *rc_bo;
   struct nouveau_bo *fence_bo;

   uint32_t pic_idx;
   uint32_t fence_seq;
   int recon_idx;
   bool have_ref;
   bool using_fallback_headers;

   /* Closed-loop VBV rate control state (CBR / VBR) */
   bool rc_init;
   double rc_qp;
   double vbv_fullness;

   /* Per-frame stashed state between begin_frame / encode_bitstream / end_frame */
   struct pipe_video_buffer *cur_source;
   struct nvc0_enc_feedback *cur_fb;
};

static inline uint32_t
nvc0_enc_mthd(uint32_t subc, uint32_t mthd, uint32_t size)
{
   return (1u << 29) | (size << 16) | (subc << 13) | (mthd >> 2);
}

static int
nvc0_enc_alloc_bo(struct nouveau_device *dev, struct nouveau_client *cli,
                  uint32_t flags, uint64_t size, struct nouveau_bo **out)
{
   int ret = nouveau_bo_new(dev, flags | NOUVEAU_BO_MAP, 256, size, NULL, out);
   if (ret)
      return ret;
   ret = nouveau_bo_map(*out, NOUVEAU_BO_RDWR, cli);
   if (ret) {
      nouveau_bo_ref(NULL, out);
      return ret;
   }
   memset((*out)->map, 0, size);
   return 0;
}

/* Minimal H.264 Annex-B bitwriter (fallback SPS/PPS if frontend omits raw_headers) */
struct nvc0_bitbuf {
   uint8_t data[256];
   int bitpos;
};

static void
bb_put_bits(struct nvc0_bitbuf *b, uint32_t val, int n)
{
   for (int i = n - 1; i >= 0; i--) {
      int byte = b->bitpos >> 3;
      int bit = 7 - (b->bitpos & 7);
      if ((val >> i) & 1)
         b->data[byte] |= (uint8_t)(1u << bit);
      b->bitpos++;
   }
}

static void
bb_put_ue(struct nvc0_bitbuf *b, uint32_t val)
{
   uint32_t v = val + 1;
   int lz = 0;
   for (uint32_t t = v >> 1; t; t >>= 1)
      lz++;
   bb_put_bits(b, 0, lz);
   bb_put_bits(b, v, lz + 1);
}

static void
bb_put_se(struct nvc0_bitbuf *b, int32_t val)
{
   uint32_t code = (val <= 0) ? (uint32_t)(-2 * val) : (uint32_t)(2 * val - 1);
   bb_put_ue(b, code);
}

static void
bb_rbsp_trailing(struct nvc0_bitbuf *b)
{
   bb_put_bits(b, 1, 1);
   while (b->bitpos & 7)
      bb_put_bits(b, 0, 1);
}

static uint32_t
nvc0_enc_append_nal(uint8_t *dst, uint32_t cap, uint8_t nal_hdr,
                    const struct nvc0_bitbuf *rbsp)
{
   uint32_t pos = 0;
   if (cap < 6)
      return 0;
   dst[pos++] = 0x00;
   dst[pos++] = 0x00;
   dst[pos++] = 0x00;
   dst[pos++] = 0x01;
   dst[pos++] = nal_hdr;

   int nbytes = rbsp->bitpos >> 3;
   int zeros = 0;
   for (int i = 0; i < nbytes && pos + 2 < cap; i++) {
      uint8_t c = rbsp->data[i];
      if (zeros == 2 && c <= 3) {
         dst[pos++] = 0x03;
         zeros = 0;
      }
      dst[pos++] = c;
      zeros = (c == 0) ? (zeros + 1) : 0;
   }
   return pos;
}

static uint32_t
nvc0_enc_pack_fallback_sps_pps(uint8_t *dst, uint32_t cap,
                               const struct nvc0_encoder *enc,
                               const struct pipe_h264_enc_picture_desc *pic,
                               int qp)
{
   uint32_t written = 0;
   uint32_t profile_idc = pic->seq.profile_idc ? pic->seq.profile_idc : 66;
   uint32_t level_idc = pic->seq.level_idc ? pic->seq.level_idc : 41;
   uint32_t mb_w = (enc->width + 15) / 16;
   uint32_t mb_h = (enc->height + 15) / 16;
   bool cabac = (profile_idc >= 77) && (pic->pic_ctrl.enc_cabac_enable != 0);

   struct nvc0_bitbuf sps = {0};
   bb_put_bits(&sps, profile_idc, 8);
   bb_put_bits(&sps, profile_idc == 66 ? 0x80 : 0x00, 8);
   bb_put_bits(&sps, level_idc, 8);
   bb_put_ue(&sps, 0);
   if (profile_idc == 100) {
      bb_put_ue(&sps, 1); /* chroma_format_idc = 4:2:0 */
      bb_put_ue(&sps, 0); /* bit_depth_luma_minus8 */
      bb_put_ue(&sps, 0); /* bit_depth_chroma_minus8 */
      bb_put_bits(&sps, 0, 1); /* qpprime_y_zero_transform_bypass */
      bb_put_bits(&sps, 0, 1); /* seq_scaling_matrix_present */
   }
   bb_put_ue(&sps, pic->seq.log2_max_frame_num_minus4);
   bb_put_ue(&sps, 2); /* pic_order_cnt_type = 2 */
   bb_put_ue(&sps, 1); /* max_num_ref_frames = 1 */
   bb_put_bits(&sps, 0, 1);
   bb_put_ue(&sps, mb_w - 1);
   bb_put_ue(&sps, mb_h - 1);
   bb_put_bits(&sps, 1, 1); /* frame_mbs_only_flag */
   bb_put_bits(&sps, 1, 1); /* direct_8x8_inference_flag */
   if ((mb_w * 16 > enc->width) || (mb_h * 16 > enc->height)) {
      bb_put_bits(&sps, 1, 1);
      bb_put_ue(&sps, 0);
      bb_put_ue(&sps, (mb_w * 16 - enc->width) / 2);
      bb_put_ue(&sps, 0);
      bb_put_ue(&sps, (mb_h * 16 - enc->height) / 2);
   } else {
      bb_put_bits(&sps, 0, 1);
   }
   bb_put_bits(&sps, 0, 1); /* vui_parameters_present_flag */
   bb_rbsp_trailing(&sps);
   written += nvc0_enc_append_nal(dst + written, cap - written, 0x67, &sps);

   struct nvc0_bitbuf pps = {0};
   bb_put_ue(&pps, 0);
   bb_put_ue(&pps, 0);
   bb_put_bits(&pps, cabac ? 1 : 0, 1);
   bb_put_bits(&pps, 0, 1);
   bb_put_ue(&pps, 0);
   bb_put_ue(&pps, 0);
   bb_put_ue(&pps, 0);
   bb_put_bits(&pps, 0, 1);
   bb_put_bits(&pps, 0, 2);
   bb_put_se(&pps, qp - 26);
   bb_put_se(&pps, 0);
   bb_put_se(&pps, 0);
   bb_put_bits(&pps, 1, 1); /* deblocking_filter_control_present */
   bb_put_bits(&pps, 0, 1);
   bb_put_bits(&pps, 0, 1);
   bb_rbsp_trailing(&pps);
   written += nvc0_enc_append_nal(dst + written, cap - written, 0x68, &pps);

   return written;
}

static void
nvc0_enc_store_bl_row(uint8_t *dst, uint32_t pitch, uint32_t dy,
                      const uint8_t *src, uint32_t width_bytes)
{
   /* Pack linear row dy into Kepler MSENC Block-Linear GOBs (block_height = 2 -> 2 GOBs = 16 rows/block).
    * In linear-PTE GART (memtype=0), each 64x8 GOB is laid out linearly as in_y * 64 + (x & 63).
    */
   uint32_t gobs_per_row = pitch >> 6;
   uint32_t blk_y = dy >> 4;
   uint32_t gob_in_blk = (dy >> 3) & 1u;
   uint32_t in_y = dy & 7u;

   for (uint32_t x = 0; x < width_bytes; x += 64) {
      uint32_t blk_x = x >> 6;
      uint32_t gob_idx = (blk_y * gobs_per_row + blk_x) * 2u + gob_in_blk;
      uint32_t off = gob_idx * 512u + in_y * 64u;
      uint32_t n = (x + 64 <= width_bytes) ? 64 : (width_bytes - x);
      memcpy(dst + off, src + x, n);
   }
}

static void
nvc0_enc_wait_fence(struct nvc0_encoder *enc, uint32_t seq)
{
   if (seq == 0)
      return;
   volatile uint32_t *fence = (volatile uint32_t *)enc->fence_bo->map;
   for (int i = 0; i < 10000; i++) {
      if ((int32_t)(fence[0] - seq) >= 0)
         return;
      if (i < 20)
         sched_yield();
      else
         usleep(50);
   }
}

static void
nvc0_enc_upload_nv12(struct nvc0_encoder *enc, struct pipe_video_buffer *src,
                     struct nouveau_bo *input_bo)
{
   struct pipe_resource *resources[VL_NUM_COMPONENTS] = {0};
   struct nvc0_context *nvc0 = nvc0_context(enc->context);

   src->get_resources(src, resources);
   if (!resources[0])
      return;

   /* Pure GPU VRAM-to-VRAM transfer via Kepler NVE4_COPY (zero CPU readback).
    * input_bo is VRAM block-linear (memtype=0xfe, tile_mode=0x10 -> block_height=2).
    * If src is a 2-layer interlaced VP3 buffer, deinterleave fields z=0/1 into
    * linear VRAM staging_bo using dst.pitch = enc->pitch * 2, then tile into input_bo.
    */
   if (src->interlaced && resources[0]->array_size >= 2) {
      uint32_t fw = MIN2(enc->width, resources[0]->width0);
      uint32_t fh = MIN2((enc->height + 1) / 2, resources[0]->height0);
      struct nv50_m2mf_rect src_r, stg_r = {0}, dst_r = {0};

      stg_r.bo = enc->staging_bo;
      stg_r.domain = NOUVEAU_BO_VRAM;
      stg_r.pitch = enc->pitch * 2;
      stg_r.width = enc->pitch;
      stg_r.height = enc->height;
      stg_r.depth = 1;
      stg_r.cpp = 1;

      for (int field = 0; field < 2; field++) {
         nv50_m2mf_rect_setup(&src_r, resources[0], 0, 0, 0, field);
         stg_r.base = field * enc->pitch;
         nvc0->m2mf_copy_rect(nvc0, &stg_r, &src_r, fw, fh);
      }

      stg_r.base = 0;
      stg_r.pitch = enc->pitch;
      dst_r.bo = input_bo;
      dst_r.base = 0;
      dst_r.domain = NOUVEAU_BO_VRAM;
      dst_r.pitch = enc->pitch;
      dst_r.width = enc->pitch;
      dst_r.height = NVC0_ENC_ALIGN256(enc->height);
      dst_r.depth = 1;
      dst_r.tile_mode = 0x10;
      dst_r.cpp = 1;
      nvc0->m2mf_copy_rect(nvc0, &dst_r, &stg_r, fw, MIN2(enc->height, fh * 2));

      if (resources[1] && resources[1]->array_size >= 2) {
         uint32_t cw = MIN2(enc->width / 2, resources[1]->width0);
         uint32_t ch = MIN2((enc->height / 2 + 1) / 2, resources[1]->height0);
         stg_r.pitch = enc->pitch * 2;
         stg_r.width = enc->pitch / 2;
         stg_r.height = enc->height / 2;
         stg_r.cpp = 2;

         for (int field = 0; field < 2; field++) {
            nv50_m2mf_rect_setup(&src_r, resources[1], 0, 0, 0, field);
            stg_r.base = enc->luma_size + field * enc->pitch;
            nvc0->m2mf_copy_rect(nvc0, &stg_r, &src_r, cw, ch);
         }

         stg_r.base = enc->luma_size;
         stg_r.pitch = enc->pitch;
         dst_r.base = enc->luma_size;
         dst_r.width = enc->pitch / 2;
         dst_r.height = NVC0_ENC_ALIGN256(enc->height) / 2;
         dst_r.cpp = 2;
         nvc0->m2mf_copy_rect(nvc0, &dst_r, &stg_r, cw, MIN2(enc->height / 2, ch * 2));
      }
   } else {
      uint32_t w = MIN2(enc->width, resources[0]->width0);
      uint32_t h = MIN2(enc->height, resources[0]->height0);
      struct nv50_m2mf_rect src_r, dst_r = {0};

      nv50_m2mf_rect_setup(&src_r, resources[0], 0, 0, 0, 0);
      dst_r.bo = input_bo;
      dst_r.base = 0;
      dst_r.domain = NOUVEAU_BO_VRAM;
      dst_r.pitch = enc->pitch;
      dst_r.width = enc->pitch;
      dst_r.height = NVC0_ENC_ALIGN256(enc->height);
      dst_r.depth = 1;
      dst_r.tile_mode = 0x10;
      dst_r.cpp = 1;
      nvc0->m2mf_copy_rect(nvc0, &dst_r, &src_r, w, h);

      if (resources[1]) {
         uint32_t cw = MIN2(enc->width / 2, resources[1]->width0);
         uint32_t ch = MIN2(enc->height / 2, resources[1]->height0);
         nv50_m2mf_rect_setup(&src_r, resources[1], 0, 0, 0, 0);
         dst_r.base = enc->luma_size;
         dst_r.width = enc->pitch / 2;
         dst_r.height = NVC0_ENC_ALIGN256(enc->height) / 2;
         dst_r.cpp = 2;
         nvc0->m2mf_copy_rect(nvc0, &dst_r, &src_r, cw, ch);
      }
   }

   PUSH_KICK(nvc0->base.pushbuf);
}

static void
nvc0_enc_begin_frame(struct pipe_video_codec *codec,
                     struct pipe_video_buffer *target,
                     struct pipe_picture_desc *picture)
{
   struct nvc0_encoder *enc = (struct nvc0_encoder *)codec;
   enc->cur_source = target;
   enc->cur_fb = NULL;
}

static void
nvc0_enc_encode_bitstream(struct pipe_video_codec *codec,
                          struct pipe_video_buffer *source,
                          struct pipe_resource *destination,
                          void **feedback)
{
   struct nvc0_encoder *enc = (struct nvc0_encoder *)codec;
   struct nvc0_enc_feedback *fb = CALLOC_STRUCT(nvc0_enc_feedback);
   if (!fb) {
      *feedback = NULL;
      return;
   }
   fb->destination = destination;
   enc->cur_source = source;
   enc->cur_fb = fb;
   *feedback = fb;
}

static int
nvc0_enc_end_frame(struct pipe_video_codec *codec,
                   struct pipe_video_buffer *target,
                   struct pipe_picture_desc *picture)
{
   struct nvc0_encoder *enc = (struct nvc0_encoder *)codec;
   struct pipe_h264_enc_picture_desc *pic = (struct pipe_h264_enc_picture_desc *)picture;
   struct nvc0_enc_feedback *fb = enc->cur_fb;
   struct pipe_video_buffer *src = enc->cur_source ? enc->cur_source : target;

   if (!fb || !src || !pic)
      return -EINVAL;

   /* Only wait if this ping-pong slot from 2 frames ago is still in flight */
   uint32_t slot = enc->pic_idx % NVC0_ENC_SLOTS;
   nvc0_enc_wait_fence(enc, enc->slot_fence[slot]);

   bool is_idr = (pic->picture_type == PIPE_H2645_ENC_PICTURE_TYPE_IDR);
   bool is_intra = is_idr || !enc->have_ref ||
                   (pic->picture_type == PIPE_H2645_ENC_PICTURE_TYPE_I);

   const struct pipe_h264_enc_rate_control *rc = &pic->rate_ctrl[0];
   bool is_rc = (rc->rate_ctrl_method == PIPE_H2645_ENC_RATE_CONTROL_METHOD_CONSTANT ||
                 rc->rate_ctrl_method == PIPE_H2645_ENC_RATE_CONTROL_METHOD_CONSTANT_SKIP ||
                 rc->rate_ctrl_method == PIPE_H2645_ENC_RATE_CONTROL_METHOD_VARIABLE ||
                 rc->rate_ctrl_method == PIPE_H2645_ENC_RATE_CONTROL_METHOD_VARIABLE_SKIP);
   bool is_cbr = (rc->rate_ctrl_method == PIPE_H2645_ENC_RATE_CONTROL_METHOD_CONSTANT ||
                  rc->rate_ctrl_method == PIPE_H2645_ENC_RATE_CONTROL_METHOD_CONSTANT_SKIP);
   int rc_min_qp = (rc->app_requested_qp_range && rc->min_qp > 0) ? (int)rc->min_qp : 10;
   int rc_max_qp = (rc->app_requested_qp_range && rc->max_qp > 0) ? (int)rc->max_qp : 51;
   double target_bpf = 0.0, vbv_size = 0.0;

   int qp;
   if (is_rc && rc->target_bitrate > 0) {
      double fps_num = rc->frame_rate_num ? (double)rc->frame_rate_num : 30.0;
      double fps_den = rc->frame_rate_den ? (double)rc->frame_rate_den : 1.0;
      target_bpf = (double)rc->target_bitrate * fps_den / fps_num;
      vbv_size = rc->vbv_buffer_size ? (double)rc->vbv_buffer_size : (double)rc->target_bitrate;
      if (!enc->rc_init) {
         double bpp = target_bpf / (double)(enc->width * enc->height);
         if (bpp < 1e-4)
            bpp = 1e-4;
         enc->rc_qp = CLAMP(28.0 - 5.0 * log2(bpp / 0.12), (double)rc_min_qp, (double)rc_max_qp);
         enc->vbv_fullness = vbv_size * 0.5;
         enc->rc_init = true;
      }
      qp = (int)CLAMP(enc->rc_qp + 0.5, (double)rc_min_qp, (double)rc_max_qp);
   } else {
      qp = is_intra ? (int)pic->quant_i_frames : (int)pic->quant_p_frames;
      if (qp <= 0 || qp > 51)
         qp = pic->init_qp ? (int)pic->init_qp : 26;
   }

   /* Collect VA-API packed raw headers (SPS/PPS/SEI/AUD), or pack fallback SPS/PPS on IDR */
   fb->hdr_bytes = 0;
   util_dynarray_foreach(&pic->raw_headers, struct pipe_enc_raw_header, hdr) {
      if (!hdr->is_slice && hdr->buffer && hdr->size > 0 &&
          fb->hdr_bytes + hdr->size <= NVC0_ENC_MAX_HDR_BYTES) {
         memcpy(fb->hdr_data + fb->hdr_bytes, hdr->buffer, hdr->size);
         fb->hdr_bytes += hdr->size;
      }
   }
   if (is_idr) {
      if (fb->hdr_bytes == 0) {
         fb->hdr_bytes = nvc0_enc_pack_fallback_sps_pps(fb->hdr_data,
                                                        NVC0_ENC_MAX_HDR_BYTES,
                                                        enc, pic, qp);
         enc->using_fallback_headers = true;
      } else {
         enc->using_fallback_headers = false;
      }
   }

   /* GPU VRAM-to-VRAM NV12 copy into block-linear input_bo[slot] (zero CPU readback) */
   nvc0_enc_upload_nv12(enc, src, enc->input_bo[slot]);

   /* Populate MSENC 0x90b7 setup buffer */
   memset(enc->setup_bo[slot]->map, 0, 4096);
   uint8_t *base = (uint8_t *)enc->setup_bo[slot]->map;
   nvenc_h264_drv_pic_setup_s *drv = (nvenc_h264_drv_pic_setup_s *)(base + 0x000);
   nvenc_h264_slice_control_s *slc = (nvenc_h264_slice_control_s *)(base + 0x200);
   nvenc_h264_me_control_s    *me  = (nvenc_h264_me_control_s    *)(base + 0x280);
   nvenc_h264_md_control_s    *md  = (nvenc_h264_md_control_s    *)(base + 0x340);
   nvenc_h264_quant_control_s *q   = (nvenc_h264_quant_control_s *)(base + 0x3c0);

   uint32_t mb_w = (enc->width + 15) / 16;
   uint32_t mb_h = (enc->height + 15) / 16;
   uint32_t profile_idc = pic->seq.profile_idc ? pic->seq.profile_idc : 66;
   uint32_t level_idc = pic->seq.level_idc ? pic->seq.level_idc : 41;
   bool cabac = pic->pic_ctrl.entropy_coding_mode_flag ||
                (profile_idc >= 77 && pic->pic_ctrl.enc_cabac_enable != 0);

   drv->magic = NV_MSENC_DRV_MAGIC_VALUE; /* 0x90b70006 */

   drv->input_cfg.frame_width_minus1 = enc->width - 1;
   drv->input_cfg.frame_height_minus1 = enc->height - 1;
   drv->input_cfg.sfc_pitch = enc->pitch;
   drv->input_cfg.sfc_pitch_chroma = enc->pitch;
   drv->input_cfg.luma_top_frm_offset = 0;
   drv->input_cfg.chroma_top_frm_offset = enc->luma_size >> 8;
   drv->input_cfg.block_height = 2; /* 2 GOBs = 16 rows per block (matches 340.108) */
   drv->input_cfg.tiled_16x16 = 0;  /* GPU Block-Linear */
   drv->input_cfg.memory_mode = 0;  /* NV12 semi-planar */

   drv->outputpic_cfg = drv->input_cfg;
   drv->outputpic_cfg.block_height = 0;
   drv->outputpic_cfg.tiled_16x16 = 1;
   drv->refpic_cfg = drv->outputpic_cfg;

   drv->sps_data.profile_idc = profile_idc;
   drv->sps_data.level_idc = level_idc;
   drv->sps_data.chroma_format_idc = 1;
   drv->sps_data.pic_order_cnt_type = pic->seq.pic_order_cnt_type <= 2 ? pic->seq.pic_order_cnt_type : 2;
   drv->sps_data.log2_max_frame_num_minus4 = pic->seq.log2_max_frame_num_minus4;
   drv->sps_data.log2_max_pic_order_cnt_lsb_minus4 = pic->seq.log2_max_pic_order_cnt_lsb_minus4;
   drv->sps_data.frame_mbs_only = 1;

   drv->pps_data.pic_param_set_id = 0;
   drv->pps_data.entropy_coding_mode_flag = cabac ? 1 : 0;
   drv->pps_data.num_ref_idx_l0_active_minus1 = pic->pic_ctrl.num_ref_idx_l0_default_active_minus1;
   drv->pps_data.num_ref_idx_l1_active_minus1 = pic->pic_ctrl.num_ref_idx_l1_default_active_minus1;
   drv->pps_data.weighted_pred_flag = pic->pic_ctrl.weighted_pred_flag;
   drv->pps_data.weighted_bipred_idc = pic->pic_ctrl.weighted_bipred_idc;
   drv->pps_data.pic_init_qp_minus26 = enc->using_fallback_headers ? (qp - 26) : pic->pic_ctrl.pic_init_qp_minus26;
   drv->pps_data.chroma_qp_index_offset = pic->pic_ctrl.chroma_qp_index_offset;
   drv->pps_data.second_chroma_qp_index_offset = pic->pic_ctrl.second_chroma_qp_index_offset;
   drv->pps_data.constrained_intra_pred_flag = pic->pic_ctrl.constrained_intra_pred_flag;
   drv->pps_data.deblocking_filter_control_present_flag = enc->using_fallback_headers
      ? 1 : pic->pic_ctrl.deblocking_filter_control_present_flag;
   drv->pps_data.transform_8x8_mode_flag = pic->pic_ctrl.transform_8x8_mode_flag;

   drv->rate_control.QP[0] = qp;
   drv->rate_control.QP[1] = qp;
   drv->rate_control.QP[2] = qp;
   drv->rate_control.minQP[0] = drv->rate_control.minQP[1] = drv->rate_control.minQP[2] = 10;
   drv->rate_control.maxQP[0] = drv->rate_control.maxQP[1] = drv->rate_control.maxQP[2] = 51;

   drv->pic_control.max_byte_count_before_resid_zero = enc->bitstream_size;
   drv->pic_control.frame_num = pic->frame_num;
   drv->pic_control.pic_order_cnt_lsb = pic->pic_order_cnt & 0xffff;
   drv->pic_control.idr_pic_id = pic->idr_pic_id;
   drv->pic_control.slice_control_offset = 0x200;
   drv->pic_control.me_control_offset    = 0x280;
   drv->pic_control.md_control_offset    = 0x340;
   drv->pic_control.q_control_offset     = 0x3c0;
   drv->pic_control.hist_buf_size        = enc->hist_size;
   drv->pic_control.bitstream_buf_size   = enc->bitstream_size;
   drv->pic_control.bitstream_start_pos  = 0;
   drv->pic_control.pic_struct           = 0; /* frame */
   drv->pic_control.pic_type             = is_idr ? 3 : (is_intra ? 2 : 0);
   drv->pic_control.ref_pic_flag         = !pic->not_referenced;
   drv->pic_control.slice_mode           = 1;
   drv->pic_control.codec                = 3; /* H.264 */
   drv->pic_control.e4byteStartCode      = 1;

   if (!is_intra) {
      drv->pic_control.l0[0] = 0;
      drv->pic_control.temp_dist_l0[0] = 1;
   }

   /* Kepler 0x90b7 slice_control int0: num_mb in bits 16:0, qp_avr in bits 24:17 */
   *(uint32_t *)slc = ((mb_w * mb_h) & 0x1ffffu) | (((uint32_t)qp & 0xffu) << 17);
   slc->qp_slice_min = qp;
   slc->qp_slice_max = qp;
   slc->force_intra = is_intra ? 1 : 0;
   slc->disable_deblocking_filter_idc = pic->dbk.disable_deblocking_filter_idc;
   slc->slice_alpha_c0_offset_div2 = pic->dbk.alpha_c0_offset_div2;
   slc->slice_beta_offset_div2 = pic->dbk.beta_offset_div2;
   slc->cabac_init_idc = pic->slice.cabac_init_idc;

   /* Kepler 0x90b7 ME control (exact offsets from libnvcuvid.so.340.108 init_me_control;
    * note: Kepler predsrc is 4 bytes smaller than Ada nvenc_drv.h, so shape0 is at +0x28
    * and mbc_mb_size is at +0x8c instead of +0x2c / +0x90).
    */
   uint8_t *me_b = (uint8_t *)me;
   me_b[0x00] = 0x02; /* refinement_mode = 1 (qpel) */
   me_b[0x01] = 0x40; /* refine_on_search_enable = 1 */
   *(uint16_t *)(me_b + 0x04) = 0x4001u; /* limit_mv: enable=1, left_mvx=-2048 */
   *(uint16_t *)(me_b + 0x06) = 0x0800u; /* top_mvy=-512 */
   *(uint16_t *)(me_b + 0x08) = 0x1fffu; /* right_mvx=+2047.75 */
   *(uint16_t *)(me_b + 0x0a) = 0x07ffu; /* bottom_mvy=+511.75 */
   me_b[0x0c] = 0x80;
   me_b[0x0d] = 0x02;
   me_b[0x0f] = 0x28;
   me_b[0x17] = 0xa0;
   /* Quality preset from VA-API compression_level / quality_modes.level:
    *   level >= 3 (or 0/default): Fast / Performance (9-pt diamond, 16x16+P-Skip — matches 340.108 fast path)
    *   level == 2: Balanced (9-pt diamond + 16x8/8x16/8x8 sub-partitions)
    *   level == 1: Quality (dual 25-pt 7-wide diamond shape0+shape1 + all sub-partitions)
    */
   unsigned qlevel = pic->quality_modes.level;
   if (qlevel == 1) {
      /* High Quality: dual 7-wide diamond (50 ME search points) */
      *(uint32_t *)(me_b + 0x28) = 0x7f1c0800u;
      *(uint32_t *)(me_b + 0x2c) = 0x0000081cu;
      *(uint32_t *)(me_b + 0x30) = 0x00000003u;
      *(uint32_t *)(me_b + 0x34) = 0x7f1c0800u;
      *(uint32_t *)(me_b + 0x38) = 0x0000081cu;
      *(uint32_t *)(me_b + 0x3c) = 0x00000003u;
   } else {
      /* Fast / Balanced: 5x3 diamond (9 ME search points, from libnvcuvid.so.340.108 0xa5932) */
      *(uint32_t *)(me_b + 0x28) = 0x1c1c0000u;
      *(uint32_t *)(me_b + 0x2c) = 0x0000001cu;
      *(uint32_t *)(me_b + 0x30) = 0x00000003u;
   }
   *(uint32_t *)(me_b + 0x8c) = 110u; /* mbc_mb_size */

   /* Kepler 0x90b7 MD control (from libnvcuvid.so.340.108 init_md_control) */
   bool fast_mode = (qlevel == 0 || qlevel >= 3);
   md->intra_luma4x4_mode_enable   = 0x1ff;
   md->intra_luma8x8_mode_enable   = pic->pic_ctrl.transform_8x8_mode_flag ? 0x1ff : 0x000;
   md->intra_luma16x16_mode_enable = 0x0f;
   md->intra_chroma_mode_enable    = 0x0f;
   md->l0_part_16x16_enable        = 1;
   md->l0_part_16x8_enable         = fast_mode ? 0 : 1;
   md->l0_part_8x16_enable         = fast_mode ? 0 : 1;
   md->l0_part_8x8_enable          = fast_mode ? 0 : 1;
   md->pskip_enable                = 1;
   md->bias_intra_16x16            = -1;
   md->intra_nxn_bias_multiplier   = 24;
   md->intra_most_prob_bias_multiplier = 4;
   md->tempmv_wt_spread_threshold  = 0xffff;
   md->tempmv_wt_distort_threshold = 0xffff;
   md->mv_cost_enable              = 1;
   md->early_intra_mode_control    = 1;
   md->early_intra_mode_type_16x16dc = 1;
   md->early_intra_mode_type_16x16h  = 1;
   md->early_intra_mode_type_16x16v  = 1;
   md->early_ip_is_final           = fast_mode ? 1 : 0;
   md->ip_search_mode              = pic->pic_ctrl.transform_8x8_mode_flag ? 0x7 : 0x5;
   md->multiply_bias_with_lambda   = 1;
   md->bias_favor_intra_16x16_early = -4;

   for (int i = 0; i < 16; i++) {
      q->dz_4x4_YI[i] = 171;
      q->dz_4x4_YP[i] = 85;
      q->dz_8x8_YI[i] = 171;
      q->dz_8x8_YP[i] = 85;
   }
   q->dz_4x4_CI = 171;
   q->dz_4x4_CP = 85;

   memset(enc->status_bo[slot]->map, 0, 256);

   struct nouveau_bo *out_recon = enc->recon_bo[enc->recon_idx];
   struct nouveau_bo *in_ref = enc->recon_bo[enc->recon_idx ^ 1];
   struct nouveau_bo *out_coloc = enc->coloc_bo[enc->recon_idx];
   struct nouveau_bo *in_coloc = enc->coloc_bo[enc->recon_idx ^ 1];
   uint32_t seq = ++enc->fence_seq;
   enc->slot_fence[slot] = seq;
   fb->fence_seq = seq;
   fb->slot = slot;
   fb->is_rc = is_rc;
   fb->is_cbr = is_cbr;
   fb->rc_min_qp = rc_min_qp;
   fb->rc_max_qp = rc_max_qp;
   fb->target_bpf = target_bpf;
   fb->vbv_size = vbv_size;

   struct nouveau_pushbuf *push = enc->push;
   struct nouveau_pushbuf_refn refs[] = {
      { enc->setup_bo[slot],  NOUVEAU_BO_GART | NOUVEAU_BO_RD },
      { enc->status_bo[slot], NOUVEAU_BO_GART | NOUVEAU_BO_WR },
      { enc->bs_bo[slot],     NOUVEAU_BO_GART | NOUVEAU_BO_WR },
      { enc->hist_bo,         NOUVEAU_BO_VRAM | NOUVEAU_BO_RDWR },
      { enc->rc_bo,           NOUVEAU_BO_GART | NOUVEAU_BO_RDWR },
      { enc->input_bo[slot],  NOUVEAU_BO_VRAM | NOUVEAU_BO_RD },
      { out_recon,            NOUVEAU_BO_VRAM | NOUVEAU_BO_RDWR },
      { in_ref,               NOUVEAU_BO_VRAM | NOUVEAU_BO_RD },
      { out_coloc,            NOUVEAU_BO_VRAM | NOUVEAU_BO_RDWR },
      { in_coloc,             NOUVEAU_BO_VRAM | NOUVEAU_BO_RD },
      { enc->fence_bo,        NOUVEAU_BO_GART | NOUVEAU_BO_WR },
   };

   if (nouveau_pushbuf_space(push, 64, 0, 0) ||
       nouveau_pushbuf_refn(push, refs, ARRAY_SIZE(refs)))
      return -ENOMEM;

   PUSH_DATA(push, nvc0_enc_mthd(0, 0x0000, 1));
   PUSH_DATA(push, enc->msenc->handle);

   PUSH_DATA(push, nvc0_enc_mthd(0, 0x0200, 1));
   PUSH_DATA(push, 1); /* NVENC_H264 */

   PUSH_DATA(push, nvc0_enc_mthd(0, 0x0700, 2));
   PUSH_DATA(push, 3u | (1u << 8)); /* CODEC_TYPE_H264 | FORCE_OUT_PIC | RCMODE_CONSTQP */
   PUSH_DATA(push, enc->pic_idx++);

   PUSH_DATA(push, nvc0_enc_mthd(0, 0x0710, 1));
   PUSH_DATA(push, (uint32_t)(enc->setup_bo[slot]->offset >> 8));

   PUSH_DATA(push, nvc0_enc_mthd(0, 0x0718, 4));
   PUSH_DATA(push, (uint32_t)(enc->status_bo[slot]->offset >> 8));
   PUSH_DATA(push, (uint32_t)(enc->bs_bo[slot]->offset >> 8));
   PUSH_DATA(push, (uint32_t)(enc->hist_bo->offset >> 8));
   PUSH_DATA(push, (uint32_t)(enc->rc_bo->offset >> 8));

   if (!is_intra) {
      PUSH_DATA(push, nvc0_enc_mthd(0, 0x0400, 1));
      PUSH_DATA(push, (uint32_t)(in_ref->offset >> 8));
   }

   PUSH_DATA(push, nvc0_enc_mthd(0, 0x0728, 6));
   PUSH_DATA(push, (uint32_t)(in_coloc->offset >> 8));
   PUSH_DATA(push, (uint32_t)(out_coloc->offset >> 8));
   PUSH_DATA(push, (uint32_t)(out_recon->offset >> 8));
   PUSH_DATA(push, (uint32_t)(enc->input_bo[slot]->offset >> 8));
   PUSH_DATA(push, (uint32_t)(in_coloc->offset >> 8));
   PUSH_DATA(push, (uint32_t)(out_coloc->offset >> 8));

   PUSH_DATA(push, nvc0_enc_mthd(0, 0x0300, 1));
   PUSH_DATA(push, 0); /* EXECUTE */

   PUSH_DATA(push, nvc0_enc_mthd(0, 0x0240, 3));
   PUSH_DATA(push, (uint32_t)(enc->fence_bo->offset >> 32));
   PUSH_DATA(push, (uint32_t)(enc->fence_bo->offset & 0xffffffffu));
   PUSH_DATA(push, seq);
   PUSH_DATA(push, nvc0_enc_mthd(0, 0x0304, 1));
   PUSH_DATA(push, 0); /* SEMAPHORE_D RELEASE */

   int ret = nouveau_pushbuf_kick(push);
   if (ret)
      return ret;

   if (!pic->not_referenced) {
      enc->recon_idx ^= 1;
      enc->have_ref = true;
   }
   return 0;
}

static void
nvc0_enc_get_feedback(struct pipe_video_codec *codec,
                      void *feedback,
                      unsigned *size,
                      struct pipe_enc_feedback_metadata *metadata)
{
   struct nvc0_encoder *enc = (struct nvc0_encoder *)codec;
   struct nvc0_enc_feedback *fb = (struct nvc0_enc_feedback *)feedback;
   if (!fb) {
      if (size)
         *size = 0;
      return;
   }

   nvc0_enc_wait_fence(enc, fb->fence_seq);

   uint32_t slot = fb->slot;
   const nvenc_pic_stat_s *st = (const nvenc_pic_stat_s *)enc->status_bo[slot]->map;
   uint32_t bs_bytes = (st->total_bit_count + 7) / 8;
   if (bs_bytes > enc->bitstream_size)
      bs_bytes = enc->bitstream_size;

   uint32_t total = 0;
   if (fb->destination) {
      uint32_t dst_cap = fb->destination->width0;
      if (fb->hdr_bytes > 0 && fb->hdr_bytes <= dst_cap) {
         pipe_buffer_write(enc->context, fb->destination, 0,
                           fb->hdr_bytes, fb->hdr_data);
         total += fb->hdr_bytes;
      }
      if (bs_bytes > 0 && total + bs_bytes <= dst_cap) {
         pipe_buffer_write(enc->context, fb->destination, total,
                           bs_bytes, enc->bs_bo[slot]->map);
         total += bs_bytes;
      }
   }

   if (fb->is_rc && fb->target_bpf > 1.0 && total > 0) {
      double actual_bits = (double)total * 8.0;
      enc->vbv_fullness = CLAMP(enc->vbv_fullness + (actual_bits - fb->target_bpf),
                                0.0, fb->vbv_size * 1.5);
      double inst_delta = 1.8 * log2(actual_bits / fb->target_bpf);
      double vbv_err = (enc->vbv_fullness - fb->vbv_size * 0.5) / (fb->vbv_size * 0.5);
      double delta = CLAMP(inst_delta + 1.5 * vbv_err, -4.0, 4.0);
      if (!fb->is_cbr && delta < 0.0 && enc->rc_qp <= 20.0)
         delta = 0.0;
      enc->rc_qp = CLAMP(enc->rc_qp + delta, (double)fb->rc_min_qp, (double)fb->rc_max_qp);
   }

   if (size)
      *size = total;
   if (metadata)
      metadata->present_metadata = PIPE_VIDEO_FEEDBACK_METADATA_TYPE_BITSTREAM_SIZE;

   FREE(fb);
}

static void
nvc0_enc_flush(struct pipe_video_codec *codec)
{
   /* Commands are already kicked in end_frame */
}

static void
nvc0_enc_destroy(struct pipe_video_codec *codec)
{
   struct nvc0_encoder *enc = (struct nvc0_encoder *)codec;
   if (!enc)
      return;

   if (enc->fence_seq > 0 && enc->fence_bo)
      nvc0_enc_wait_fence(enc, enc->fence_seq);

   nouveau_bo_ref(NULL, &enc->fence_bo);
   nouveau_bo_ref(NULL, &enc->rc_bo);
   nouveau_bo_ref(NULL, &enc->coloc_bo[0]);
   nouveau_bo_ref(NULL, &enc->coloc_bo[1]);
   nouveau_bo_ref(NULL, &enc->recon_bo[0]);
   nouveau_bo_ref(NULL, &enc->recon_bo[1]);
   nouveau_bo_ref(NULL, &enc->hist_bo);
   nouveau_bo_ref(NULL, &enc->staging_bo);
   for (int i = 0; i < NVC0_ENC_SLOTS; i++) {
      nouveau_bo_ref(NULL, &enc->input_bo[i]);
      nouveau_bo_ref(NULL, &enc->bs_bo[i]);
      nouveau_bo_ref(NULL, &enc->status_bo[i]);
      nouveau_bo_ref(NULL, &enc->setup_bo[i]);
   }
   nouveau_pushbuf_del(&enc->push);
   nouveau_bufctx_del(&enc->bctx);
   nouveau_object_del(&enc->msenc);
   nouveau_object_del(&enc->channel);
   FREE(enc);
}

static bool
nvc0_has_kepler_msenc(int chipset)
{
   return chipset == 0xe4 || chipset == 0xe6 || chipset == 0xe7;
}

int
nvc0_screen_get_video_param(struct pipe_screen *pscreen,
                            enum pipe_video_profile profile,
                            enum pipe_video_entrypoint entrypoint,
                            enum pipe_video_cap param)
{
   const int chipset = nouveau_screen(pscreen)->device->chipset;

   if (entrypoint == PIPE_VIDEO_ENTRYPOINT_ENCODE) {
      if (!nvc0_has_kepler_msenc(chipset))
         return 0;

      bool is_h264 = (u_reduce_video_profile(profile) == PIPE_VIDEO_FORMAT_MPEG4_AVC);
      if (profile != PIPE_VIDEO_PROFILE_UNKNOWN && !is_h264)
         return 0;

      switch (param) {
      case PIPE_VIDEO_CAP_SUPPORTED:
         return profile == PIPE_VIDEO_PROFILE_MPEG4_AVC_BASELINE ||
                profile == PIPE_VIDEO_PROFILE_MPEG4_AVC_CONSTRAINED_BASELINE ||
                profile == PIPE_VIDEO_PROFILE_MPEG4_AVC_MAIN ||
                profile == PIPE_VIDEO_PROFILE_MPEG4_AVC_HIGH;
      case PIPE_VIDEO_CAP_MAX_WIDTH:
         return 4096;
      case PIPE_VIDEO_CAP_MAX_HEIGHT:
         return 4096;
      case PIPE_VIDEO_CAP_MIN_WIDTH:
         return 64;
      case PIPE_VIDEO_CAP_MIN_HEIGHT:
         return 64;
      case PIPE_VIDEO_CAP_SUPPORTS_PROGRESSIVE:
         return 1;
      case PIPE_VIDEO_CAP_ENC_MAX_SLICES_PER_FRAME:
         return 1;
      case PIPE_VIDEO_CAP_ENC_SLICES_STRUCTURE:
         return PIPE_VIDEO_CAP_SLICE_STRUCTURE_NONE;
      case PIPE_VIDEO_CAP_ENC_MAX_REFERENCES_PER_FRAME:
         return 1;
      case PIPE_VIDEO_CAP_ENC_QUALITY_LEVEL:
         return 3;
      default:
         return 0;
      }
   }

   if (entrypoint == PIPE_VIDEO_ENTRYPOINT_BITSTREAM &&
       param == PIPE_VIDEO_CAP_SUPPORTS_PROGRESSIVE)
      return true;

   return nouveau_vp3_screen_get_video_param(pscreen, profile, entrypoint, param);
}

struct pipe_video_codec *
nvc0_create_encoder(struct pipe_context *context,
                    const struct pipe_video_codec *templ)
{
   struct nvc0_context *nvc0 = nvc0_context(context);
   struct nouveau_screen *screen = &nvc0->screen->base;
   struct nouveau_device *dev = screen->device;

   if (!nvc0_has_kepler_msenc(dev->chipset) ||
       u_reduce_video_profile(templ->profile) != PIPE_VIDEO_FORMAT_MPEG4_AVC)
      return NULL;

   struct nvc0_encoder *enc = CALLOC_STRUCT(nvc0_encoder);
   if (!enc)
      return NULL;

   enc->base = *templ;
   enc->base.context = context;
   enc->base.destroy = nvc0_enc_destroy;
   enc->base.begin_frame = nvc0_enc_begin_frame;
   enc->base.encode_bitstream = nvc0_enc_encode_bitstream;
   enc->base.end_frame = nvc0_enc_end_frame;
   enc->base.flush = nvc0_enc_flush;
   enc->base.get_feedback = nvc0_enc_get_feedback;

   enc->context = context;
   enc->client = nvc0->base.client;
   enc->width = templ->width;
   enc->height = templ->height;
   enc->pitch = NVC0_ENC_ALIGN256(enc->width);
   enc->luma_size = NVC0_ENC_ALIGN256(enc->pitch * NVC0_ENC_ALIGN256(enc->height));
   enc->chroma_size = NVC0_ENC_ALIGN256(enc->pitch * (NVC0_ENC_ALIGN256(enc->height) / 2));
   enc->surface_size = enc->luma_size + enc->chroma_size;
   enc->bitstream_size = MAX2(2 * 1024 * 1024, enc->surface_size);
   enc->hist_size = NVC0_ENC_ALIGN256(HIST_BLOCK_SIZE * ((enc->width + 15) / 16) * 4);

   struct nve0_fifo fifo_data = { .engine = NOUVEAU_FIFO_ENGINE_MSENC };
   if (nouveau_object_new(&dev->object, 0, NOUVEAU_FIFO_CHANNEL_CLASS,
                          &fifo_data, sizeof(fifo_data), &enc->channel) ||
       nouveau_object_new(enc->channel, 0x90b7, GK104_MSENC, NULL, 0, &enc->msenc) ||
       nouveau_bufctx_new(enc->client, 1, &enc->bctx) ||
       nouveau_pushbuf_new(enc->client, enc->channel, 4, 32 * 1024, &enc->push)) {
      nvc0_enc_destroy(&enc->base);
      return NULL;
   }
   enc->push->user_priv = enc->bctx;

   uint32_t coloc_size = NVC0_ENC_ALIGN256(((enc->width + 15) / 16) * ((enc->height + 15) / 16) * 64);

   union nouveau_bo_config bl_cfg = {
      .nvc0 = { .memtype = 0xfe, .tile_mode = 0x10 },
   };
   for (int i = 0; i < NVC0_ENC_SLOTS; i++) {
      if (nvc0_enc_alloc_bo(dev, enc->client, NOUVEAU_BO_GART, 4096, &enc->setup_bo[i]) ||
          nvc0_enc_alloc_bo(dev, enc->client, NOUVEAU_BO_GART, 4096, &enc->status_bo[i]) ||
          nvc0_enc_alloc_bo(dev, enc->client, NOUVEAU_BO_GART, enc->bitstream_size, &enc->bs_bo[i]) ||
          nouveau_bo_new(dev, NOUVEAU_BO_VRAM, 256, enc->surface_size, &bl_cfg, &enc->input_bo[i])) {
         nvc0_enc_destroy(&enc->base);
         return NULL;
      }
   }

   if (nvc0_enc_alloc_bo(dev, enc->client, NOUVEAU_BO_VRAM, enc->hist_size, &enc->hist_bo) ||
       nouveau_bo_new(dev, NOUVEAU_BO_VRAM, 256, enc->surface_size, NULL, &enc->staging_bo) ||
       nvc0_enc_alloc_bo(dev, enc->client, NOUVEAU_BO_VRAM, enc->surface_size, &enc->recon_bo[0]) ||
       nvc0_enc_alloc_bo(dev, enc->client, NOUVEAU_BO_VRAM, enc->surface_size, &enc->recon_bo[1]) ||
       nvc0_enc_alloc_bo(dev, enc->client, NOUVEAU_BO_VRAM, coloc_size, &enc->coloc_bo[0]) ||
       nvc0_enc_alloc_bo(dev, enc->client, NOUVEAU_BO_VRAM, coloc_size, &enc->coloc_bo[1]) ||
       nvc0_enc_alloc_bo(dev, enc->client, NOUVEAU_BO_GART, 4096, &enc->rc_bo) ||
       nvc0_enc_alloc_bo(dev, enc->client, NOUVEAU_BO_GART, 4096, &enc->fence_bo)) {
      nvc0_enc_destroy(&enc->base);
      return NULL;
   }

   return &enc->base;
}
