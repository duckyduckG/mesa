/*
 * Copyright © 2018 Rob Clark <robclark@freedesktop.org>
 * SPDX-License-Identifier: MIT
 *
 * Authors:
 *    Rob Clark <robclark@freedesktop.org>
 */

#ifndef FD5_RESOURCE_H_
#define FD5_RESOURCE_H_

#include "freedreno_resource.h"

uint32_t fd5_layout_resource(struct fd_resource *rsc, enum fd_layout_type type);
bool fd5_can_do_ubwc(const struct pipe_resource *tmpl);
bool fd5_layout_resource_for_handle(struct fd_resource *rsc,
                                    struct winsys_handle *handle);
bool fd5_is_format_supported(struct pipe_screen *pscreen,
                             enum pipe_format fmt,
                             uint64_t modifier);
void fd5_clear_ubwc(struct fd_batch *batch, struct fd_resource *rsc) assert_dt;
void fd5_validate_format(struct fd_context *ctx, struct fd_resource *rsc,
                         enum pipe_format format) assert_dt;

#endif /* FD5_RESOURCE_H_ */
