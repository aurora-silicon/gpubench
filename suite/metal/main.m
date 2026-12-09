// SPDX-License-Identifier: GPL-2.0-only
/* gpubench-mtl: the standard suite's Metal executor. It mirrors suite/vk test
 * for test: same dimensions (gb_params.h), same stream engine semantics, same
 * result lines (gb_common). See suite/README.md. */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>
#include <unistd.h>

#include "gb_common.h"
#include "gb_games_ref.h"
#include "gb_params.h"
#include "gb_wave1_ref.h"
#include "gb_wave2_ref.h"
#include "msl_sources.h"

/* ======================= context ======================= */

static id<MTLDevice> g_dev;
static id<MTLLibrary> g_lib;

static void
ctx_init(void)
{
   if (g_dev)
      return;
   g_dev = MTLCreateSystemDefaultDevice();
   if (!g_dev)
      gb_die("no Metal device");
   MTLCompileOptions *opts = [MTLCompileOptions new];
   NSError *err = nil;
   g_lib = [g_dev newLibraryWithSource:[NSString stringWithUTF8String:gb_msl_source] options:opts error:&err];
   if (!g_lib)
      gb_die("MSL compile failed: %s", err.localizedDescription.UTF8String);
}

static id<MTLCommandQueue>
new_queue(int depth)
{
   int max = depth + 16 > 64 ? depth + 16 : 64;
   return [g_dev newCommandQueueWithMaxCommandBufferCount:max];
}

static id<MTLComputePipelineState>
cpipe(const char *fn)
{
   NSError *err = nil;
   id<MTLFunction> f = [g_lib newFunctionWithName:[NSString stringWithUTF8String:fn]];
   if (!f)
      gb_die("no function %s", fn);
   id<MTLComputePipelineState> p = [g_dev newComputePipelineStateWithFunction:f error:&err];
   if (!p)
      gb_die("compute pipeline %s: %s", fn, err.localizedDescription.UTF8String);
   return p;
}

static id<MTLRenderPipelineState>
rpipe(const char *vs, const char *fs, bool blend)
{
   MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
   d.vertexFunction = [g_lib newFunctionWithName:[NSString stringWithUTF8String:vs]];
   d.fragmentFunction = [g_lib newFunctionWithName:[NSString stringWithUTF8String:fs]];
   d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
   if (blend) {
      MTLRenderPipelineColorAttachmentDescriptor *c = d.colorAttachments[0];
      c.blendingEnabled = YES;
      c.sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
      c.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
      c.rgbBlendOperation = MTLBlendOperationAdd;
      c.sourceAlphaBlendFactor = MTLBlendFactorOne;
      c.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
      c.alphaBlendOperation = MTLBlendOperationAdd;
   }
   NSError *err = nil;
   id<MTLRenderPipelineState> p = [g_dev newRenderPipelineStateWithDescriptor:d error:&err];
   if (!p)
      gb_die("render pipeline %s/%s: %s", vs, fs, err.localizedDescription.UTF8String);
   return p;
}

static const MTLResourceOptions SHARED = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
static const MTLResourceOptions PRIVATE = MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked;

static id<MTLBuffer>
buf(size_t size, bool host)
{
   id<MTLBuffer> b = [g_dev newBufferWithLength:size options:host ? SHARED : PRIVATE];
   if (!b)
      gb_die("buffer of %zu bytes failed", size);
   return b;
}

static id<MTLTexture>
tex_mode(uint32_t w, uint32_t h, MTLTextureUsage usage, bool tracked)
{
   MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                width:w
                                                                               height:h
                                                                            mipmapped:NO];
   d.storageMode = MTLStorageModePrivate;
   d.usage = usage;
   d.hazardTrackingMode = tracked ? MTLHazardTrackingModeTracked : MTLHazardTrackingModeUntracked;
   id<MTLTexture> t = [g_dev newTextureWithDescriptor:d];
   if (!t)
      gb_die("texture %ux%u failed", w, h);
   return t;
}

static id<MTLTexture>
tex(uint32_t w, uint32_t h, MTLTextureUsage usage)
{
   return tex_mode(w, h, usage, false);
}

static void
mtl_buf_upload(id<MTLBuffer> dst, const void *src, size_t bytes)
{
   id<MTLBuffer> stg = buf(bytes, true);
   memcpy(stg.contents, src, bytes);
   id<MTLCommandQueue> q = [g_dev newCommandQueue];
   id<MTLCommandBuffer> cb = [q commandBuffer];
   id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
   [b copyFromBuffer:stg sourceOffset:0 toBuffer:dst destinationOffset:0 size:bytes];
   [b endEncoding];
   [cb commit];
   [cb waitUntilCompleted];
}

static void
mtl_buf_readback(id<MTLBuffer> src, void *dst, size_t bytes)
{
   id<MTLBuffer> stg = buf(bytes, true);
   id<MTLCommandQueue> q = [g_dev newCommandQueue];
   id<MTLCommandBuffer> cb = [q commandBuffer];
   id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
   [b copyFromBuffer:src sourceOffset:0 toBuffer:stg destinationOffset:0 size:bytes];
   [b endEncoding];
   [cb commit];
   [cb waitUntilCompleted];
   memcpy(dst, stg.contents, bytes);
}

static void
mtl_tex_readback(id<MTLTexture> src, void *dst, uint32_t w, uint32_t h, size_t bpp)
{
   size_t bytes = (size_t)w * h * bpp;
   id<MTLBuffer> stg = buf(bytes, true);
   id<MTLCommandQueue> q = [g_dev newCommandQueue];
   id<MTLCommandBuffer> cb = [q commandBuffer];
   id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
   [b copyFromTexture:src
          sourceSlice:0
          sourceLevel:0
         sourceOrigin:MTLOriginMake(0, 0, 0)
           sourceSize:MTLSizeMake(w, h, 1)
             toBuffer:stg
    destinationOffset:0
 destinationBytesPerRow:w * bpp
 destinationBytesPerImage:bytes];
   [b endEncoding];
   [cb commit];
   [cb waitUntilCompleted];
   memcpy(dst, stg.contents, bytes);
}

static id<MTLBuffer>
buf_tracked(size_t size, bool host)
{
   MTLResourceOptions opts = (host ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate) |
                             MTLResourceHazardTrackingModeTracked;
   id<MTLBuffer> b = [g_dev newBufferWithLength:size options:opts];
   if (!b)
      gb_die("tracked buffer of %zu bytes failed", size);
   return b;
}

static MTLRenderPassDescriptor *
pass_desc(id<MTLTexture> t)
{
   MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
   rp.colorAttachments[0].texture = t;
   rp.colorAttachments[0].loadAction = MTLLoadActionClear;
   rp.colorAttachments[0].storeAction = MTLStoreActionStore;
   rp.colorAttachments[0].clearColor = MTLClearColorMake(0.1, 0.2, 0.3, 1.0);
   return rp;
}

static int
print_info(void)
{
   ctx_init();
   struct gb_json j;
   gb_json_init(&j);
   gb_json_obj_begin(&j, NULL);
   gb_json_str(&j, "schema", "gpubench-info/1");
   gb_json_str(&j, "api", "metal");
   gb_json_str(&j, "device_name", g_dev.name.UTF8String);
   gb_json_str(&j, "os_version", [NSProcessInfo processInfo].operatingSystemVersionString.UTF8String);
   char build[64] = "";
   size_t bl = sizeof(build);
   sysctlbyname("kern.osversion", build, &bl, NULL, 0);
   gb_json_str(&j, "os_build", build);
   char model[64] = "";
   size_t ml = sizeof(model);
   sysctlbyname("hw.model", model, &ml, NULL, 0);
   gb_json_str(&j, "hw_model", model);
   const char *fam = "unknown";
   if (@available(macOS 14.0, *)) {
      if ([g_dev supportsFamily:MTLGPUFamilyApple9]) fam = "apple9";
      else if ([g_dev supportsFamily:MTLGPUFamilyApple8]) fam = "apple8";
      else if ([g_dev supportsFamily:MTLGPUFamilyApple7]) fam = "apple7";
   }
   gb_json_str(&j, "gpu_family", fam);
   gb_json_int(&j, "recommended_working_set_bytes", (int64_t)g_dev.recommendedMaxWorkingSetSize);
   gb_json_bool(&j, "unified_memory", g_dev.hasUnifiedMemory);
   gb_json_bool(&j, "counter_sampling_stage_boundary",
                [g_dev supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]);
   gb_json_obj_end(&j);
   puts(j.buf);
   gb_json_free(&j);
   return 0;
}

/* ======================= streams ======================= */

typedef void (^GBEncode)(id<MTLCommandBuffer> cb, uint64_t k);
typedef void (^GBDone)(uint64_t k);

@interface GBStream : NSObject
@property(nonatomic, strong) id<MTLCommandQueue> queue;
@property(nonatomic) int depth;
@property(nonatomic, strong) NSMutableArray *cbs;
@property(nonatomic, copy) GBEncode encode;
@property(nonatomic, copy) GBDone done;
@property(nonatomic) uint64_t value;
@property(nonatomic, copy) void (^encodeOutput)(id<MTLCommandBuffer>, int);
@property(nonatomic) int firstOutput;
@property(nonatomic) BOOL failed;
@property(nonatomic) uint64_t *submit_ns;
@end

@implementation GBStream
- (instancetype)initWithQueue:(id<MTLCommandQueue>)q depth:(int)d encode:(GBEncode)e done:(GBDone)dn
{
   self = [super init];
   _queue = q;
   _depth = d;
   _encode = e;
   _done = dn;
   _cbs = [NSMutableArray arrayWithCapacity:d];
   for (int i = 0; i < d; i++)
      [_cbs addObject:[NSNull null]];
   _submit_ns = calloc(d, sizeof(uint64_t));
   return self;
}
- (void)dealloc
{
   free(_submit_ns);
}
@end

static BOOL
cb_ok(id<MTLCommandBuffer> cb)
{
   if (cb.status == MTLCommandBufferStatusError) {
      gb_log("command buffer error: %s", cb.error.localizedDescription.UTF8String);
      return NO;
   }
   return YES;
}

static id<MTLCommandBuffer>
new_cb(id<MTLCommandQueue> q)
{
   return [q commandBufferWithUnretainedReferences];
}

static double
stream_once(GBStream *s)
{
   uint64_t v = s.value + 1;
   double us;
   @autoreleasepool {
      id<MTLCommandBuffer> cb = new_cb(s.queue);
      s.encode(cb, v);
      uint64_t t0 = gb_now_ns();
      [cb commit];
      [cb waitUntilCompleted];
      uint64_t t1 = gb_now_ns();
      if (!cb_ok(cb))
         return -1;
      us = (t1 - t0) / 1e3;
   }
   s.value = v;
   if (s.done)
      s.done(v);
   return us;
}

static int
stream_run(GBStream *s, bool timed, uint64_t t0, uint64_t warmup_ns, int nwin, uint64_t win_ns, struct gb_pass *out)
{
   memset(out, 0, sizeof(*out));
   out->nwin = nwin;
   out->win_s = win_ns / 1e9;
   out->timed = timed;
   const uint64_t tm0 = t0 + warmup_ns, t_end = tm0 + (uint64_t)nwin * win_ns;
   const uint64_t base = s.value;
   const int depth = s.depth;
   uint64_t k = 0, done = 0;
   double last_end = 0;
   bool have_last = false;
   NSMutableArray *cbs = s.cbs;
   uint64_t *submit_ns = s.submit_ns;

   gb_sleep_until_ns(t0);
   for (;;) {
      @autoreleasepool {
         uint64_t now = gb_now_ns();
         bool full = k - done >= (uint64_t)depth;
         if (!full && now >= t_end)
            break;
         if (full) {
            int slot = done % depth;
            id<MTLCommandBuffer> cb = cbs[slot];
            [cb waitUntilCompleted];
            uint64_t t = gb_now_ns();
            if (!cb_ok(cb)) {
               s.failed = YES;
               break;
            }
            bool measured = t >= tm0 && t < t_end;
            if (measured) {
               out->win_count[(t - tm0) / win_ns]++;
               gb_samples_push(&out->latency, (t - submit_ns[slot]) / 1e3);
            }
            if (timed) {
               double a = cb.GPUStartTime, b = cb.GPUEndTime;
               if (measured) {
                  gb_samples_push(&out->gpu, (b - a) * 1e6);
                  if (have_last)
                     gb_samples_push(&out->gap, (a - last_end) * 1e6);
               }
               last_end = b;
               have_last = true;
            }
            cbs[slot] = [NSNull null];
            if (s.done)
               s.done(base + done + 1);
            done++;
            continue;
         }
         int slot = k % depth;
         uint64_t r0 = gb_now_ns();
         id<MTLCommandBuffer> cb = new_cb(s.queue);
         if (s.encodeOutput)
            s.encodeOutput(cb, s.firstOutput + slot);
         else
            s.encode(cb, base + k + 1);
         uint64_t r1 = gb_now_ns();
         submit_ns[slot] = r1;
         [cb commit];
         uint64_t r2 = gb_now_ns();
         cbs[slot] = cb;
         if (r0 >= tm0 && r0 < t_end) {
            gb_samples_push(&out->record_cpu, (r1 - r0) / 1e3);
            gb_samples_push(&out->submit_cpu, (r2 - r1) / 1e3);
         }
         k++;
      }
   }
   /* drain (not counted) */
   for (; done < k; done++) {
      @autoreleasepool {
         id<MTLCommandBuffer> cb = cbs[done % depth];
         if ([cb isKindOfClass:[NSNull class]])
            continue;
         [cb waitUntilCompleted];
         if (!cb_ok(cb)) s.failed = YES;
         cbs[done % depth] = [NSNull null];
         if (s.done)
            s.done(base + done + 1);
      }
   }
   s.value = base + k;
   for (int i = 0; i < nwin; i++)
      out->submits += out->win_count[i];
   out->failed = s.failed;
   return s.failed ? -1 : 0;
}

/* ======================= stream-test driver (mirrors gb_vk.c) ======================= */

struct mtest {
   const char *name;
   const char *const *known;
   int depths[GB_MAX_DEPTHS];
   int nd;
   bool report_first, no_timed;
   bool check_exempt; /* no output to check: --verify records an exempt check */
   id (*setup)(const struct gb_opts *o, char *err, size_t n);
   void (*encode)(id state, id<MTLCommandBuffer> cb, uint64_t k);
   void (*derive)(const struct gb_opts *o, struct gb_result *r, const struct gb_samples *us);
   void (*check)(id state, struct gb_check *chk);
   void (*reset_outputs)(id state, int count);
   void (*encode_output)(id state, id<MTLCommandBuffer> cb, int output);
   void (*check_output)(id state, int output, struct gb_check *chk);
   /* Overwrites the checked output before each depth's stream. */
   void (*poison)(id state);
};

static GBStream *
test_stream(const struct mtest *t, id st, int depth, int firstOutput)
{
   GBStream *s = [[GBStream alloc] initWithQueue:new_queue(depth) depth:depth
      encode:^(id<MTLCommandBuffer> cb, uint64_t k) { t->encode(st, cb, k); } done:nil];
   if (t->encode_output) {
      s.encodeOutput = ^(id<MTLCommandBuffer> cb, int slot) { t->encode_output(st, cb, slot); };
      s.firstOutput = firstOutput;
   }
   return s;
}

struct thr {
   void *s; /* GBStream, bridged */
   bool timed;
   uint64_t t0, warm, win;
   int nwin;
   struct gb_pass pass;
   pthread_t th;
};

static void *
thr_main(void *p)
{
   struct thr *t = p;
   @autoreleasepool {
      stream_run((__bridge GBStream *)t->s, t->timed, t->t0, t->warm, t->nwin, t->win, &t->pass);
   }
   return NULL;
}

static void
run_threads(NSArray *streams, bool timed, uint64_t t0, uint64_t warm, int nwin, uint64_t win, struct gb_pass *out)
{
   int n = (int)streams.count;
   struct thr *t = calloc(n, sizeof(*t));
   for (int i = 0; i < n; i++) {
      t[i] = (struct thr){.s = (__bridge void *)streams[i], .timed = timed, .t0 = t0, .warm = warm,
                          .win = win, .nwin = nwin};
      pthread_create(&t[i].th, NULL, thr_main, &t[i]);
   }
   memset(out, 0, sizeof(*out));
   for (int i = 0; i < n; i++) {
      pthread_join(t[i].th, NULL);
      gb_pass_merge(out, &t[i].pass);
      gb_pass_free(&t[i].pass);
   }
   free(t);
}

static void
finish_result(const struct gb_opts *o, const struct mtest *t, enum gb_mode mode, int depth, struct gb_pass *u,
              struct gb_pass *ti, double first_us, int units, const struct gb_check *chk)
{
   struct gb_result r;
   gb_result_begin(&r, o, mode, depth, NULL);
   gb_result_run_info(&r, o->warmup_ms, o->runs, o->run_ms);
   if (u->failed || (ti && ti->failed)) {
      gb_result_finish(&r, "fail", NULL, "command buffer error");
      return;
   }
   if (!u->submits) {
      gb_result_finish(&r, "fail", NULL, "no completions in the measured windows");
      return;
   }
   gb_result_stream_metrics(&r, u, ti);
   if (first_us >= 0)
      gb_result_metric1(&r, "first_us", "us", true, first_us);
   if (t->derive) {
      struct gb_samples us = {0};
      gb_pass_rate(u, &us);
      t->derive(o, &r, &us);
      gb_samples_free(&us);
   }
   gb_result_end_metrics(&r);
   gb_json_obj_begin(&r.j, "counts");
   gb_json_int(&r.j, "submits", (int64_t)u->submits);
   if (mode != GB_MODE_QUEUE)
      gb_json_int(&r.j, mode == GB_MODE_PROCS ? "procs" : "queues", units);
   gb_json_obj_end(&r.j);
   if (t->check_exempt && o->verify) {
      gb_result_check_exempt(&r, "submissions have no output");
   } else if (chk && chk->done) {
      gb_result_check(&r, chk);
      if (!chk->valid) {
         gb_result_finish(&r, "fail", NULL, "output does not match the reference");
         return;
      }
   }
   gb_result_finish(&r, "ok", "us_per_submit", NULL);
}

static void
run_step(const struct mtest *t, id st, NSArray<GBStream *> *streams, const struct gb_run_step *step,
         uint64_t start, struct gb_pass *p)
{
   GBStream *first = streams.firstObject;
   NSUInteger n = streams.count;
   uint64_t base[n];
   for (NSUInteger i = 0; i < n; i++) base[i] = streams[i].value;
   if (t->reset_outputs && !start)
      t->reset_outputs(st, (int)n * first.depth);
   if (!start) start = gb_now_ns() + (n > 1 ? 20000000ull : 0);
   if (n == 1)
      stream_run(first, step->timed, start, step->warm_ns, step->nwin, step->win_ns, p);
   else
      run_threads(streams, step->timed, start, step->warm_ns, step->nwin, step->win_ns, p);
   if (!t->check_output || step->warm_only || p->failed) return;
   for (NSUInteger i = 0; i < n; i++) {
      GBStream *s = streams[i];
      uint64_t used = s.value - base[i];
      for (int slot = 0; slot < s.depth && (uint64_t)slot < used; slot++) {
         struct gb_check check = {0};
         t->check_output(st, s.firstOutput + slot, &check);
         gb_merge_check(&p->check, &check);
      }
   }
}

static int
run_child(const struct gb_opts *o, const struct mtest *t)
{
   ctx_init();
   char err[256] = "";
   id st = t->setup(o, err, sizeof(err));
   if (!st) {
      gb_log("child setup failed: %s", err);
      return 1;
   }
   NSArray *streams = @[test_stream(t, st, 1, 0)];
   struct gb_pass prime;
   struct gb_run_step prime_step = {.nwin = 1, .win_ns = 30000000ull};
   run_step(t, st, streams, &prime_step, 0, &prime);
   bool prime_failed = prime.failed || (prime.check.done && !prime.check.valid);
   gb_pass_free(&prime);
   if (prime_failed) return 1;
   if (t->check) {
      struct gb_check chk = {0};
      t->check(st, &chk);
      if (chk.done && !chk.valid) {
         gb_log("child output does not match the reference");
         return 1;
      }
   }
   gb_child_ready();
   struct gb_run_step step;
   bool stopped = false;
   for (int i = 0; gb_run_step(o, o->timestamps && !t->no_timed, t->reset_outputs != NULL, i, &step); i++) {
      if (t->reset_outputs) {
         t->reset_outputs(st, 1);
         gb_child_ready();
      }
      uint64_t t0 = gb_child_recv_u64();
      if (!t0) { stopped = true; break; }
      struct gb_pass p;
      run_step(t, st, streams, &step, t0, &p);
      gb_pass_put(1, &p);
      gb_pass_free(&p);
   }
   if (!stopped) gb_child_recv_u64(); /* parent has collected the final window */
   return 0;
}

static int
run_stream_test(const struct gb_opts *o, const struct mtest *t)
{
   if (!gb_check_params(o, t->known)) {
      gb_result_simple(o, o->mode, 0, NULL, "fail", "unknown parameter");
      return 1;
   }
   if (o->child)
      return run_child(o, t);
   const int *depths = o->ndepths ? o->depths : t->depths;
   int nd = o->ndepths ? o->ndepths : t->nd;

   const bool do_timed = o->timestamps && !t->no_timed;

   if (o->mode == GB_MODE_PROCS) {
      for (int di = 0; di < nd; di++) {
         int n = depths[di];
         struct gb_child *ch = calloc(n, sizeof(*ch));
         if (gb_spawn_children(o, n, ch)) {
            gb_result_simple(o, GB_MODE_PROCS, n, NULL, "fail", "child process failed to start or set up");
            for (int i = 0; i < n; i++)
               if (ch[i].pid)
                  gb_child_reap(&ch[i]);
            free(ch);
            continue;
         }
         struct gb_pass u = {0}, ti = {0};
         bool bad = gb_measure_children(o, ch, n, do_timed, t->reset_outputs != NULL, &u, &ti) != 0;
         for (int i = 0; i < n; i++) {
            gb_child_send_u64(&ch[i], 0);
            gb_child_reap(&ch[i]);
         }
         if (bad)
            u.failed = true;
         gb_merge_check(&u.check, &ti.check);
         finish_result(o, t, GB_MODE_PROCS, n, &u, do_timed ? &ti : NULL, -1, n, &u.check);
         gb_pass_free(&u);
         gb_pass_free(&ti);
         free(ch);
      }
      return 0;
   }

   ctx_init();
   char err[256] = "";
   id st = t->setup(o, err, sizeof(err));
   if (!st) {
      for (int i = 0; i < nd; i++)
         gb_result_simple(o, o->mode, depths[i], NULL, "skip", err[0] ? err : "setup failed");
      return 0;
   }
   bool first = t->report_first;
   for (int di = 0; di < nd; di++) {
      @autoreleasepool {
         int n = depths[di];
         struct gb_pass u = {0}, ti = {0};
         double first_us = -1;
         if (t->poison)
            t->poison(st);
         bool multi = o->mode == GB_MODE_QUEUES;
         NSMutableArray<GBStream *> *streams = [NSMutableArray array];
         for (int i = 0; i < (multi ? n : 1); i++)
            [streams addObject:test_stream(t, st, multi ? 1 : n, i)];
         if (!multi && first) {
            first_us = stream_once(streams.firstObject);
            first = false;
         }
         struct gb_run_step step;
         for (int ix = 0; gb_run_step(o, do_timed, t->reset_outputs != NULL, ix, &step); ix++) {
            struct gb_pass p;
            run_step(t, st, streams, &step, 0, &p);
            gb_collect_step(step.timed ? &ti : &u, &p, &step);
            if (u.failed || ti.failed) break;
         }
         struct gb_check chk = u.check;
         gb_merge_check(&chk, &ti.check);
         if (t->check && !u.failed && !ti.failed)
            t->check(st, &chk);
         finish_result(o, t, o->mode, n, &u, do_timed ? &ti : NULL, first_us, n, &chk);
         gb_pass_free(&u);
         gb_pass_free(&ti);
      }
   }
   return 0;
}

/* ======================= tests ======================= */

static const char *const no_params[] = {NULL};
static const char *const kind_params[] = {"kind", NULL};
static const char *const rh_params[] = {"kind", "res", NULL};
static const char *const tvb_params[] = {"tris", NULL};
#define DEPTHS_ALL {1, 2, 4, 8, 16, 32, 64}, 7

static bool
parse_res(const char *s, uint32_t *w, uint32_t *h)
{
   if (!strcmp(s, "720p")) *w = 1280, *h = 720;
   else if (!strcmp(s, "1080p")) *w = 1920, *h = 1080;
   else if (!strcmp(s, "1440p")) *w = 2560, *h = 1440;
   else if (!strcmp(s, "2160p")) *w = 3840, *h = 2160;
   else return false;
   return true;
}

/* ---- state objects ---- */

@interface GBState : NSObject
@property(nonatomic, strong) id<MTLComputePipelineState> cp;
@property(nonatomic, strong) id<MTLRenderPipelineState> rp;
@property(nonatomic, strong) id<MTLBuffer> a, b;
@property(nonatomic, strong) id<MTLTexture> t;
@property(nonatomic) int kind;
@property(nonatomic) uint32_t n;
/* --verify: stamp is the last encoded value; fresh skips one poison of an untouched output. */
@property(nonatomic) bool verify, fresh;
@property(nonatomic) uint32_t stamp, expectedCrc;
@end
@implementation GBState
@end

enum { K_ALU, K_BW, K_TRI, K_CLEAR, K_FILL, K_GEOM, K_TVB, K_B2B, K_B2I, K_FILLBUF, K_LIGHT };

static void
encode_light(GBState *st, id<MTLCommandBuffer> cb, uint64_t k)
{
   id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
   uint32_t v = (uint32_t)k;
   if (st.verify)
      st.stamp = v;
   [e setComputePipelineState:st.cp];
   [e setBuffer:st.a offset:0 atIndex:0];
   [e setBytes:&v length:4 atIndex:1];
   [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(GB_LIGHT_LOCAL, 1, 1)];
   [e endEncoding];
}

static GBState *
light_state(void)
{
   GBState *st = [GBState new];
   st.kind = K_LIGHT;
   st.cp = cpipe("light_main");
   st.a = buf(4096, true);
   return st;
}

static void
encode_render(GBState *st, id<MTLCommandBuffer> cb, uint64_t k)
{
   id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:pass_desc(st.t)];
   if (st.verify)
      st.stamp = (uint32_t)k & 255;
   if (st.kind != K_CLEAR) {
      float color[4] = {(float)(k & 255) / 255.0f, 0.5f, 0.25f, 0.5f};
      [e setRenderPipelineState:st.rp];
      [e setFragmentBytes:color length:16 atIndex:0];
      switch (st.kind) {
      case K_TRI: [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3]; break;
      case K_FILL:
         [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 instanceCount:GB_FILL_LAYERS];
         break;
      case K_GEOM: [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 * GB_GEOM_TRIS]; break;
      case K_TVB: [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 * st.n]; break;
      default: break;
      }
   }
   [e endEncoding];
}

static GBState *
render_state(int kind, uint32_t w, uint32_t h, uint32_t tris)
{
   GBState *st = [GBState new];
   st.kind = kind;
   st.n = tris;
   st.t = tex(w, h, MTLTextureUsageRenderTarget);
   switch (kind) {
   case K_TRI: st.rp = rpipe("fs_vert", "color_frag", false); break;
   case K_FILL: st.rp = rpipe("fs_vert", "color_frag", true); break;
   case K_GEOM: st.rp = rpipe("geom_vert", "color_frag", false); break;
   case K_TVB: st.rp = rpipe("tvb_vert", "color_frag", false); break;
   default: break;
   }
   return st;
}

/* ---- --verify for the classic cases ----
 * The references and CRCs match suite/vk/src/tests.c. The outputs are
 * poisoned before each depth's stream and read after it drains. */
static const float CLASSIC_CLEAR[4] = {0.1f, 0.2f, 0.3f, 1.0f};

static void *
check_alloc(size_t bytes)
{
   void *data = malloc(bytes);
   if (!data)
      gb_die("output check allocation failed");
   return data;
}

static uint32_t *
bw_reference(void)
{
   uint32_t *data = check_alloc(GB_BW_BYTES);
   for (size_t i = 0; i < GB_BW_BYTES / sizeof(*data); i++) {
      float f = (float)(i & 255);
      memcpy(&data[i], &f, sizeof(f));
   }
   return data;
}

static uint32_t *
copy_reference(void)
{
   uint32_t *data = check_alloc(GB_COPY_BYTES);
   for (uint32_t i = 0; i < GB_COPY_BYTES / sizeof(*data); i++)
      data[i] = i * 1664525u + 1013904223u;
   return data;
}

/* Sets up a classic state for --verify: initialized inputs, the reference CRC,
 * and hazard-tracked outputs where successive submits write different values. */
static id
classic_verify(GBState *st, const struct gb_opts *o)
{
   if (!st || !o->verify)
      return st;
   st.verify = true;
   switch (st.kind) {
   case K_LIGHT:
      st.a = buf_tracked(st.a.length, true);
      break;
   case K_TRI:
   case K_CLEAR:
   case K_FILL:
   case K_GEOM:
   case K_TVB:
      st.t = tex_mode((uint32_t)st.t.width, (uint32_t)st.t.height, st.t.usage, true);
      break;
   case K_BW: {
      uint32_t *ref = bw_reference();
      mtl_buf_upload(st.a, ref, GB_BW_BYTES);
      st.expectedCrc = gb_crc32(ref, GB_BW_BYTES);
      free(ref);
      break;
   }
   case K_B2B:
   case K_B2I: {
      uint32_t *ref = copy_reference();
      mtl_buf_upload(st.a, ref, GB_COPY_BYTES);
      st.expectedCrc = gb_crc32(ref, GB_COPY_BYTES);
      free(ref);
      break;
   }
   case K_FILLBUF: {
      size_t bytes = st.b.length;
      uint8_t *ref = check_alloc(bytes);
      memset(ref, 0x3f, bytes);
      st.expectedCrc = gb_crc32(ref, bytes);
      free(ref);
      break;
   }
   default:
      break;
   }
   return st;
}

static void
classic_poison(id state)
{
   GBState *s = state;
   if (!s.verify)
      return;
   if (s.fresh) {
      s.fresh = false;
      return;
   }
   id<MTLBuffer> b = nil;
   id<MTLTexture> t = nil;
   switch (s.kind) {
   case K_LIGHT:
   case K_ALU: b = s.a; break;
   case K_BW:
   case K_B2B:
   case K_FILLBUF: b = s.b; break;
   default: t = s.t; break;
   }
   id<MTLCommandQueue> q = [g_dev newCommandQueue];
   id<MTLCommandBuffer> cb = [q commandBuffer];
   id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
   if (b)
      [e fillBuffer:b range:NSMakeRange(0, b.length) value:0xa5];
   if (t) {
      size_t row = (size_t)t.width * 4, bytes = row * t.height;
      id<MTLBuffer> p = buf(bytes, true);
      memset(p.contents, 0xa5, bytes);
      [e copyFromBuffer:p
               sourceOffset:0
          sourceBytesPerRow:row
        sourceBytesPerImage:bytes
                 sourceSize:MTLSizeMake(t.width, t.height, 1)
                  toTexture:t
           destinationSlice:0
           destinationLevel:0
          destinationOrigin:MTLOriginMake(0, 0, 0)];
   }
   [e endEncoding];
   [cb commit];
   [cb waitUntilCompleted];
}

static void
render_check(GBState *s, struct gb_check *chk)
{
   uint32_t w = (uint32_t)s.t.width, h = (uint32_t)s.t.height;
   size_t pixels = (size_t)w * h;
   uint8_t *img = check_alloc(4 * pixels);
   mtl_tex_readback(s.t, img, w, h, 4);
   /* Geometry and TVB check one known covered pixel. Vulkan's row 0 is NDC
    * y = -1, which is Metal's bottom row: geom checks the bottom-left pixel and
    * TVB the bottom-right pixel of its first sliver. */
   const uint8_t *got = img;
   if (s.kind == K_GEOM || s.kind == K_TVB) {
      got = img + 4 * ((size_t)(h - 1) * w + (s.kind == K_TVB ? w - 1 : 0));
      pixels = 1;
   }
   uint8_t *want = check_alloc(4 * pixels);
   bool valid = true;
   float color[4] = {s.stamp / 255.0f, 0.5f, 0.25f, 0.5f};
   for (size_t i = 0; i < pixels; i++) {
      for (unsigned c = 0; c < 4; c++) {
         float expected = s.kind == K_CLEAR ? CLASSIC_CLEAR[c] : color[c];
         if (s.kind == K_FILL)
            expected = c == 3 ? 1.0f : expected + (CLASSIC_CLEAR[c] - expected) / (1u << GB_FILL_LAYERS);
         size_t offset = 4 * i + c;
         want[offset] = lroundf(expected * 255.0f);
         valid &= abs((int)got[offset] - want[offset]) <= 2;
      }
   }
   chk->done = true;
   chk->valid = valid;
   chk->crc = gb_crc32(got, 4 * pixels);
   chk->expected = gb_crc32(want, 4 * pixels);
   if (!valid)
      gb_log("render output mismatch: crc 0x%08x vs 0x%08x", chk->crc, chk->expected);
   free(want);
   free(img);
}

static void
classic_check(id state, struct gb_check *chk)
{
   GBState *s = state;
   if (!s.verify)
      return;
   switch (s.kind) {
   case K_LIGHT: {
      uint32_t got[GB_LIGHT_LOCAL], want[GB_LIGHT_LOCAL];
      for (uint32_t i = 0; i < GB_LIGHT_LOCAL; i++)
         want[i] = s.stamp + i;
      mtl_buf_readback(s.a, got, sizeof(got));
      gb_check_words(chk, got, want, gb_crc32(want, sizeof(want)), GB_LIGHT_LOCAL);
      break;
   }
   case K_ALU: {
      enum { WORDS = GB_ALU_GROUPS * GB_ALU_LOCAL, STRIDE = GB_ALU_LOCAL - 1,
             SAMPLES = (WORDS + STRIDE - 1) / STRIDE };
      float *got = check_alloc(WORDS * sizeof(float));
      float samples[SAMPLES], want[SAMPLES];
      bool valid = true;
      mtl_buf_readback(s.a, got, WORDS * sizeof(float));
      for (unsigned i = 0, j = 0; i < WORDS; i += STRIDE, j++) {
         samples[j] = got[i];
         want[j] = gb_alu_reference(i);
         valid &= isfinite(samples[j]) && fabsf(samples[j] - want[j]) <= 0.001f;
      }
      chk->done = true;
      chk->valid = valid;
      chk->crc = gb_crc32(samples, sizeof(samples));
      chk->expected = gb_crc32(want, sizeof(want));
      if (!valid)
         gb_log("ALU output mismatch: crc 0x%08x vs 0x%08x", chk->crc, chk->expected);
      free(got);
      break;
   }
   case K_BW: {
      uint32_t *got = check_alloc(GB_BW_BYTES), *want = bw_reference();
      mtl_buf_readback(s.b, got, GB_BW_BYTES);
      gb_check_words(chk, got, want, s.expectedCrc, GB_BW_BYTES / sizeof(*got));
      free(want);
      free(got);
      break;
   }
   case K_B2B:
   case K_B2I: {
      uint32_t *got = check_alloc(GB_COPY_BYTES), *want = copy_reference();
      if (s.kind == K_B2I)
         mtl_tex_readback(s.t, got, GB_COPY_DIM, GB_COPY_DIM, 4);
      else
         mtl_buf_readback(s.b, got, GB_COPY_BYTES);
      gb_check_words(chk, got, want, s.expectedCrc, GB_COPY_BYTES / sizeof(*got));
      free(want);
      free(got);
      break;
   }
   case K_FILLBUF: {
      /* copy.bw kind=fill and diag.fill: every byte is 0x3f. */
      size_t bytes = s.b.length, words = bytes / sizeof(uint32_t), i = 0;
      uint32_t *got = check_alloc(bytes);
      mtl_buf_readback(s.b, got, bytes);
      while (i < words && got[i] == 0x3f3f3f3fu)
         i++;
      chk->done = true;
      chk->crc = gb_crc32(got, bytes);
      chk->expected = s.expectedCrc;
      chk->valid = i == words && chk->crc == chk->expected;
      if (i < words)
         gb_log("output mismatch at word %zu: got 0x%08x, want 0x3f3f3f3f", i, got[i]);
      free(got);
      break;
   }
   default:
      render_check(s, chk);
      break;
   }
}

/* Mirrors the Vulkan executor: --verify checks the classic cases in mode=queue only. */
static int
run_classic(const struct gb_opts *o, const struct mtest *t)
{
   if (o->verify && o->mode != GB_MODE_QUEUE) {
      const int *depths = o->ndepths ? o->depths : t->depths;
      int nd = o->ndepths ? o->ndepths : t->nd;
      for (int i = 0; i < nd; i++)
         gb_result_simple(o, o->mode, depths[i], NULL, "skip", "output verification supports mode=queue");
      return 0;
   }
   return run_stream_test(o, t);
}

/* ---- submit.empty ---- */
static id
empty_setup(const struct gb_opts *o, char *e, size_t n)
{
   return [NSObject new];
}

static void
empty_encode(id st, id<MTLCommandBuffer> cb, uint64_t k)
{
}

static const struct mtest t_submit_empty = {.name = "submit.empty", .known = no_params, .depths = DEPTHS_ALL,
                                            .no_timed = true, .check_exempt = true, .setup = empty_setup,
                                            .encode = empty_encode};

/* ---- compute.light ---- */
static id
cl_setup(const struct gb_opts *o, char *e, size_t n)
{
   return classic_verify(light_state(), o);
}

static void
cl_encode(id st, id<MTLCommandBuffer> cb, uint64_t k)
{
   encode_light(st, cb, k);
}

static const struct mtest t_compute_light = {.name = "compute.light", .known = no_params, .depths = DEPTHS_ALL,
                                             .setup = cl_setup, .encode = cl_encode, .check = classic_check,
                                             .poison = classic_poison};

/* ---- compute.heavy ---- */
static void
ch_derive(const struct gb_opts *o, struct gb_result *r, const struct gb_samples *us)
{
   if (!strcmp(gb_param(o, "kind", "alu"), "bw"))
      gb_derive_rate(r, "gbps", "GB/s", us, 2.0 * GB_BW_BYTES / 1e9 * 1e6);
   else
      gb_derive_rate(r, "gflops", "GFLOP/s", us, GB_ALU_FLOP / 1e9 * 1e6);
}

static GBState *
heavy_state(const char *kind)
{
   GBState *st = [GBState new];
   if (!strcmp(kind, "alu")) {
      st.kind = K_ALU;
      st.cp = cpipe("alu_main");
      st.a = buf(GB_ALU_GROUPS * GB_ALU_LOCAL * 4, false);
   } else if (!strcmp(kind, "bw")) {
      st.kind = K_BW;
      st.cp = cpipe("bw_main");
      st.a = buf(GB_BW_BYTES, false);
      st.b = buf(GB_BW_BYTES, false);
   } else
      return nil;
   return st;
}

static void
encode_heavy(GBState *s, id<MTLCommandBuffer> cb)
{
   id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
   [e setComputePipelineState:s.cp];
   [e setBuffer:s.a offset:0 atIndex:0];
   if (s.kind == K_BW) {
      [e setBuffer:s.b offset:0 atIndex:1];
      [e dispatchThreadgroups:MTLSizeMake(GB_BW_BYTES / 16 / GB_BW_LOCAL, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(GB_BW_LOCAL, 1, 1)];
   } else {
      struct { uint32_t iters; float a, b; } pc = {GB_ALU_ITERS, GB_ALU_A, GB_ALU_B};
      [e setBytes:&pc length:sizeof(pc) atIndex:1];
      [e dispatchThreadgroups:MTLSizeMake(GB_ALU_GROUPS, 1, 1) threadsPerThreadgroup:MTLSizeMake(GB_ALU_LOCAL, 1, 1)];
   }
   [e endEncoding];
}

static id
ch_setup(const struct gb_opts *o, char *e, size_t n)
{
   GBState *st = heavy_state(gb_param(o, "kind", "alu"));
   if (!st)
      snprintf(e, n, "kind must be alu or bw");
   return classic_verify(st, o);
}

static void
ch_encode(id st, id<MTLCommandBuffer> cb, uint64_t k)
{
   encode_heavy(st, cb);
}

static const struct mtest t_compute_heavy = {.name = "compute.heavy", .known = kind_params, .depths = DEPTHS_ALL,
                                             .setup = ch_setup, .encode = ch_encode, .derive = ch_derive,
                                             .check = classic_check, .poison = classic_poison};

/* ---- render.light / render.heavy / render.tvb ---- */
static void
r_encode(id st, id<MTLCommandBuffer> cb, uint64_t k)
{
   encode_render(st, cb, k);
}

static id
rl_setup(const struct gb_opts *o, char *e, size_t n)
{
   const char *kind = gb_param(o, "kind", "tri");
   if (!strcmp(kind, "tri"))
      return classic_verify(render_state(K_TRI, GB_LIGHT_DIM, GB_LIGHT_DIM, 0), o);
   if (!strcmp(kind, "clear"))
      return classic_verify(render_state(K_CLEAR, GB_LIGHT_DIM, GB_LIGHT_DIM, 0), o);
   snprintf(e, n, "kind must be tri or clear");
   return nil;
}

static const struct mtest t_render_light = {.name = "render.light", .known = kind_params, .depths = DEPTHS_ALL,
                                            .setup = rl_setup, .encode = r_encode, .check = classic_check,
                                            .poison = classic_poison};

static void
rh_derive(const struct gb_opts *o, struct gb_result *r, const struct gb_samples *us)
{
   uint32_t w = 1920, h = 1080;
   parse_res(gb_param(o, "res", "1080p"), &w, &h);
   if (!strcmp(gb_param(o, "kind", "fill"), "geom"))
      gb_derive_rate(r, "mtri_s", "Mtri/s", us, GB_GEOM_TRIS / 1e6 * 1e6);
   else
      gb_derive_rate(r, "gpix_s", "Gpix/s", us, (double)w * h * GB_FILL_LAYERS / 1e9 * 1e6);
}

static id
rh_setup(const struct gb_opts *o, char *e, size_t n)
{
   uint32_t w, h;
   if (!parse_res(gb_param(o, "res", "1080p"), &w, &h)) {
      snprintf(e, n, "res must be 720p, 1080p, 1440p or 2160p");
      return nil;
   }
   const char *kind = gb_param(o, "kind", "fill");
   if (!strcmp(kind, "fill"))
      return classic_verify(render_state(K_FILL, w, h, 0), o);
   if (!strcmp(kind, "geom"))
      return classic_verify(render_state(K_GEOM, w, h, 0), o);
   snprintf(e, n, "kind must be fill or geom");
   return nil;
}

static const struct mtest t_render_heavy = {.name = "render.heavy", .known = rh_params, .depths = DEPTHS_ALL,
                                            .setup = rh_setup, .encode = r_encode, .derive = rh_derive,
                                            .check = classic_check, .poison = classic_poison};

static void
tvb_derive(const struct gb_opts *o, struct gb_result *r, const struct gb_samples *us)
{
   gb_derive_rate(r, "mtri_s", "Mtri/s", us, gb_param_int(o, "tris", 262144) / 1e6 * 1e6);
}

static id
tvb_setup(const struct gb_opts *o, char *e, size_t n)
{
   long tris = gb_param_int(o, "tris", 262144);
   if (tris < 1 || tris > (16 << 20)) {
      snprintf(e, n, "tris out of range");
      return nil;
   }
   return classic_verify(render_state(K_TVB, GB_TVB_W, GB_TVB_H, (uint32_t)tris), o);
}

static const struct mtest t_render_tvb = {.name = "render.tvb", .known = tvb_params, .depths = {1, 4}, .nd = 2,
                                          .report_first = true, .setup = tvb_setup, .encode = r_encode,
                                          .derive = tvb_derive, .check = classic_check, .poison = classic_poison};

/* ---- copy.bw ---- */
static void
copy_derive(const struct gb_opts *o, struct gb_result *r, const struct gb_samples *us)
{
   gb_derive_rate(r, "gbps", "GB/s", us, GB_COPY_BYTES / 1e9 * 1e6);
}

static id
copy_setup(const struct gb_opts *o, char *e, size_t n)
{
   const char *kind = gb_param(o, "kind", "buf2buf");
   GBState *st = [GBState new];
   if (!strcmp(kind, "buf2buf")) {
      st.kind = K_B2B;
      st.a = buf(GB_COPY_BYTES, false);
      st.b = buf(GB_COPY_BYTES, false);
   } else if (!strcmp(kind, "buf2img")) {
      st.kind = K_B2I;
      st.a = buf(GB_COPY_BYTES, false);
      st.t = tex(GB_COPY_DIM, GB_COPY_DIM, MTLTextureUsageShaderRead);
   } else if (!strcmp(kind, "fill")) {
      st.kind = K_FILLBUF;
      st.b = buf(GB_COPY_BYTES, false);
   } else {
      snprintf(e, n, "kind must be buf2buf, buf2img or fill");
      return nil;
   }
   return classic_verify(st, o);
}

static void
copy_encode(id state, id<MTLCommandBuffer> cb, uint64_t k)
{
   GBState *s = state;
   id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
   switch (s.kind) {
   case K_B2B:
      [e copyFromBuffer:s.a sourceOffset:0 toBuffer:s.b destinationOffset:0 size:GB_COPY_BYTES];
      break;
   case K_B2I:
      [e copyFromBuffer:s.a
               sourceOffset:0
          sourceBytesPerRow:GB_COPY_DIM * 4
        sourceBytesPerImage:GB_COPY_BYTES
                 sourceSize:MTLSizeMake(GB_COPY_DIM, GB_COPY_DIM, 1)
                  toTexture:s.t
           destinationSlice:0
           destinationLevel:0
          destinationOrigin:MTLOriginMake(0, 0, 0)];
      break;
   default:
      [e fillBuffer:s.b range:NSMakeRange(0, GB_COPY_BYTES) value:0x3f];
      break;
   }
   [e endEncoding];
}

static const struct mtest t_copy_bw = {.name = "copy.bw", .known = kind_params, .depths = {1, 4}, .nd = 2,
                                       .setup = copy_setup, .encode = copy_encode, .derive = copy_derive,
                                       .check = classic_check, .poison = classic_poison};

/* ---- diag.fill: copy.bw kind=fill with a variable size and an optional pre-touch ---- */
static const char *const diag_fill_params[] = {"size_mib", "init", "storage", NULL};

static uint64_t
diag_fill_bytes(const struct gb_opts *o)
{
   return (uint64_t)gb_param_int(o, "size_mib", 64) << 20;
}

static id
diag_fill_setup(const struct gb_opts *o, char *e, size_t n)
{
   long mib = gb_param_int(o, "size_mib", 64), init = gb_param_int(o, "init", 0);
   const char *storage = gb_param(o, "storage", "private");
   bool shared = !strcmp(storage, "shared");
   if (mib < 1 || mib > 1024 || (init != 0 && init != 1) || (!shared && strcmp(storage, "private"))) {
      snprintf(e, n, "size_mib 1..1024, init 0|1, storage private|shared");
      return nil;
   }
   GBState *st = [GBState new];
   st.kind = K_FILLBUF;
   st.n = (uint32_t)mib;
   st.b = buf((size_t)mib << 20, shared);
   /* With init=0 the first stream touches the pages, so --verify does not pre-touch them. */
   st.fresh = !init;
   if (init) {
      /* One fill before timing: later fills overwrite pages the GPU has already written. */
      id<MTLCommandQueue> q = [g_dev newCommandQueue];
      id<MTLCommandBuffer> cb = [q commandBuffer];
      id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
      [b fillBuffer:st.b range:NSMakeRange(0, (NSUInteger)mib << 20) value:0];
      [b endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
   }
   return classic_verify(st, o);
}

static void
diag_fill_encode(id state, id<MTLCommandBuffer> cb, uint64_t k)
{
   GBState *s = state;
   id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
   [e fillBuffer:s.b range:NSMakeRange(0, (NSUInteger)s.n << 20) value:0x3f];
   [e endEncoding];
}

static void
diag_fill_derive(const struct gb_opts *o, struct gb_result *r, const struct gb_samples *us)
{
   gb_derive_rate(r, "gbps", "GB/s", us, diag_fill_bytes(o) / 1e9 * 1e6);
}

static const struct mtest t_diag_fill = {.name = "diag.fill", .known = diag_fill_params, .depths = {1, 4},
                                         .nd = 2, .setup = diag_fill_setup, .encode = diag_fill_encode,
                                         .derive = diag_fill_derive, .check = classic_check,
                                         .poison = classic_poison};

/* ---- query ---- */
static int
run_query(const struct gb_opts *o)
{
   static const char *const known[] = {"kind", NULL};
   if (!gb_check_params(o, known)) {
      gb_result_simple(o, o->mode, 1, NULL, "fail", "unknown parameter");
      return 1;
   }
   const char *kind = gb_param(o, "kind", "timestamp");
   bool occl = !strcmp(kind, "occlusion");
   if (!occl && strcmp(kind, "timestamp")) {
      gb_result_simple(o, o->mode, 1, NULL, "fail", "kind must be timestamp or occlusion");
      return 1;
   }
   ctx_init();
   static const int defd[] = {1, 16};
   const int *depths = o->ndepths ? o->depths : defd;
   int nd = o->ndepths ? o->ndepths : 2;
   const uint64_t W = (uint64_t)o->warmup_ms * 1000000ull, R = (uint64_t)o->run_ms * 1000000ull;
   GBState *base_st = occl ? render_state(K_TRI, GB_LIGHT_DIM, GB_LIGHT_DIM, 0) : light_state();
   id<MTLCounterSampleBuffer> sb = nil;
   id<MTLBuffer> vis = nil;
   if (!occl) {
      if (![g_dev supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) {
         gb_result_simple(o, GB_MODE_QUEUE, 1, NULL, "skip", "no stage-boundary counter sampling");
         return 0;
      }
      id<MTLCounterSet> ts = nil;
      for (id<MTLCounterSet> cs in g_dev.counterSets)
         if ([cs.name isEqualToString:MTLCommonCounterSetTimestamp])
            ts = cs;
      if (!ts) {
         gb_result_simple(o, GB_MODE_QUEUE, 1, NULL, "skip", "no timestamp counter set");
         return 0;
      }
      MTLCounterSampleBufferDescriptor *d = [MTLCounterSampleBufferDescriptor new];
      d.counterSet = ts;
      d.storageMode = MTLStorageModeShared;
      d.sampleCount = 2 * GB_QRING;
      NSError *err = nil;
      sb = [g_dev newCounterSampleBufferWithDescriptor:d error:&err];
      if (!sb) {
         gb_result_simple(o, GB_MODE_QUEUE, 1, NULL, "skip", "counter sample buffer failed");
         return 0;
      }
   } else {
      vis = buf(8 * GB_QRING, true);
   }
   __block struct gb_samples readback = {0};
   __block bool collect = false;
   GBEncode qenc;
   if (!occl) {
      qenc = ^(id<MTLCommandBuffer> cb, uint64_t k) {
         uint32_t i = (uint32_t)(k % GB_QRING);
         MTLComputePassDescriptor *cpd = [MTLComputePassDescriptor computePassDescriptor];
         cpd.sampleBufferAttachments[0].sampleBuffer = sb;
         cpd.sampleBufferAttachments[0].startOfEncoderSampleIndex = 2 * i;
         cpd.sampleBufferAttachments[0].endOfEncoderSampleIndex = 2 * i + 1;
         id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDescriptor:cpd];
         uint32_t v = (uint32_t)k;
         [e setComputePipelineState:base_st.cp];
         [e setBuffer:base_st.a offset:0 atIndex:0];
         [e setBytes:&v length:4 atIndex:1];
         [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(GB_LIGHT_LOCAL, 1, 1)];
         [e endEncoding];
      };
   } else {
      qenc = ^(id<MTLCommandBuffer> cb, uint64_t k) {
         uint32_t i = (uint32_t)(k % GB_QRING);
         MTLRenderPassDescriptor *rp = pass_desc(base_st.t);
         rp.visibilityResultBuffer = vis;
         id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
         float color[4] = {1, 1, 1, 1};
         [e setRenderPipelineState:base_st.rp];
         [e setFragmentBytes:color length:16 atIndex:0];
         [e setVisibilityResultMode:MTLVisibilityResultModeBoolean offset:8 * i];
         [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
         [e setVisibilityResultMode:MTLVisibilityResultModeDisabled offset:0];
         [e endEncoding];
      };
   }
   GBDone qdone = ^(uint64_t k) {
      uint32_t i = (uint32_t)(k % GB_QRING);
      uint64_t t0 = gb_now_ns();
      volatile uint64_t sink = 0;
      if (!occl) {
         NSData *d = [sb resolveCounterRange:NSMakeRange(2 * i, 2)];
         if (d.length >= 16)
            sink = ((const uint64_t *)d.bytes)[1];
      } else {
         sink = ((volatile uint64_t *)vis.contents)[i];
      }
      (void)sink;
      uint64_t t1 = gb_now_ns();
      if (collect)
         gb_samples_push(&readback, (t1 - t0) / 1e3);
   };
   GBEncode benc = occl ? ^(id<MTLCommandBuffer> cb, uint64_t k) { encode_render(base_st, cb, k); }
                        : ^(id<MTLCommandBuffer> cb, uint64_t k) { encode_light(base_st, cb, k); };
   for (int di = 0; di < nd; di++) {
      @autoreleasepool {
         int d = depths[di];
         struct gb_pass bp = {0}, qp = {0};
         GBStream *s = [[GBStream alloc] initWithQueue:new_queue(d) depth:d encode:benc done:nil];
         stream_run(s, false, gb_now_ns(), W, o->runs, R, &bp);
         s = [[GBStream alloc] initWithQueue:new_queue(d) depth:d encode:qenc done:qdone];
         gb_samples_clear(&readback);
         collect = true;
         stream_run(s, false, gb_now_ns(), W, o->runs, R, &qp);
         collect = false;
         struct gb_result r;
         gb_result_begin(&r, o, GB_MODE_QUEUE, d, NULL);
         gb_result_run_info(&r, o->warmup_ms, o->runs, o->run_ms);
         if (bp.failed || qp.failed || !qp.submits || !bp.submits) {
            gb_result_finish(&r, "fail", NULL, "command buffer error or no completions");
         } else {
            gb_result_stream_metrics(&r, &qp, NULL);
            struct gb_samples bus = {0}, qus = {0};
            gb_pass_rate(&bp, &bus);
            gb_pass_rate(&qp, &qus);
            gb_result_metric(&r, "base_us_per_submit", "us", true, &bus, true);
            gb_result_metric1(&r, "overhead_us", "us", true, gb_median(&qus) - gb_median(&bus));
            gb_result_metric(&r, "readback_us", "us", true, &readback, false);
            gb_samples_free(&bus);
            gb_samples_free(&qus);
            gb_result_finish(&r, "ok", "overhead_us", NULL);
         }
         gb_pass_free(&bp);
         gb_pass_free(&qp);
      }
   }
   gb_samples_free(&readback);
   return 0;
}

/* ---- concurrent.cr ---- */
struct cr_thr {
   void *s;
   uint64_t t0, warm, win;
   int nwin;
   struct gb_pass pass;
   pthread_t th;
};

static void *
cr_thr_main(void *p)
{
   struct cr_thr *t = p;
   @autoreleasepool {
      stream_run((__bridge GBStream *)t->s, false, t->t0, t->warm, t->nwin, t->win, &t->pass);
   }
   return NULL;
}

static int
run_concurrent(const struct gb_opts *o)
{
   static const char *const known[] = {"mode", NULL};
   if (!gb_check_params(o, known)) {
      gb_result_simple(o, GB_MODE_QUEUE, 1, NULL, "fail", "unknown parameter");
      return 1;
   }
   ctx_init();
   const char *mode = gb_param(o, "mode", "queues");
   const uint64_t W = (uint64_t)o->warmup_ms * 1000000ull, R = (uint64_t)o->run_ms * 1000000ull;
   if (!strcmp(mode, "queues")) {
      const int depth = GB_CR_DEPTH;
      GBState *ch = heavy_state("alu");
      GBState *rh = render_state(K_FILL, 1920, 1080, 0);
      GBStream *sc = [[GBStream alloc] initWithQueue:new_queue(depth) depth:depth
                                              encode:^(id<MTLCommandBuffer> cb, uint64_t k) { encode_heavy(ch, cb); }
                                                done:nil];
      GBStream *sr = [[GBStream alloc] initWithQueue:new_queue(depth) depth:depth
                                              encode:^(id<MTLCommandBuffer> cb, uint64_t k) { encode_render(rh, cb, k); }
                                                done:nil];
      struct gb_pass ca, ra;
      stream_run(sc, false, gb_now_ns(), W, o->runs, R, &ca);
      stream_run(sr, false, gb_now_ns(), W, o->runs, R, &ra);
      uint64_t t0 = gb_now_ns() + 20000000ull;
      struct cr_thr th[2] = {{.s = (__bridge void *)sc, .t0 = t0, .warm = W, .win = R, .nwin = o->runs},
                             {.s = (__bridge void *)sr, .t0 = t0, .warm = W, .win = R, .nwin = o->runs}};
      for (int i = 0; i < 2; i++)
         pthread_create(&th[i].th, NULL, cr_thr_main, &th[i]);
      for (int i = 0; i < 2; i++)
         pthread_join(th[i].th, NULL);
      struct gb_result r;
      gb_result_begin(&r, o, GB_MODE_QUEUES, 2 * depth,
                      (const char *const[]){"compute=compute.heavy:alu", "render=render.heavy:fill:1080p", NULL});
      gb_result_run_info(&r, o->warmup_ms, o->runs, o->run_ms);
      struct gb_samples s[4] = {0};
      gb_pass_rate(&ca, &s[0]);
      gb_pass_rate(&ra, &s[1]);
      gb_pass_rate(&th[0].pass, &s[2]);
      gb_pass_rate(&th[1].pass, &s[3]);
      bool bad = ca.failed || ra.failed || th[0].pass.failed || th[1].pass.failed;
      for (int i = 0; i < 4; i++)
         bad |= !s[i].n;
      if (bad) {
         gb_result_finish(&r, "fail", NULL, "command buffer error or no completions");
      } else {
         gb_result_metric(&r, "compute_alone_us", "us", true, &s[0], true);
         gb_result_metric(&r, "render_alone_us", "us", true, &s[1], true);
         gb_result_metric(&r, "compute_conc_us", "us", true, &s[2], true);
         gb_result_metric(&r, "render_conc_us", "us", true, &s[3], true);
         double ov = gb_median(&s[0]) / gb_median(&s[2]) + gb_median(&s[1]) / gb_median(&s[3]);
         gb_result_metric1(&r, "overlap", "x", false, ov);
         gb_result_finish(&r, "ok", "overlap", NULL);
      }
      for (int i = 0; i < 4; i++)
         gb_samples_free(&s[i]);
      gb_pass_free(&ca);
      gb_pass_free(&ra);
      gb_pass_free(&th[0].pass);
      gb_pass_free(&th[1].pass);
      return 0;
   }
   if (!strcmp(mode, "interleave")) {
      const int depth = GB_IL_DEPTH;
      GBState *cl = light_state();
      GBState *rl = render_state(K_TRI, GB_LIGHT_DIM, GB_LIGHT_DIM, 0);
      struct gb_pass pc, pr, pi;
      GBStream *s = [[GBStream alloc] initWithQueue:new_queue(depth) depth:depth
                                             encode:^(id<MTLCommandBuffer> cb, uint64_t k) { encode_light(cl, cb, k); }
                                               done:nil];
      stream_run(s, false, gb_now_ns(), W, o->runs, R, &pc);
      s = [[GBStream alloc] initWithQueue:new_queue(depth) depth:depth
                                   encode:^(id<MTLCommandBuffer> cb, uint64_t k) { encode_render(rl, cb, k); }
                                     done:nil];
      stream_run(s, false, gb_now_ns(), W, o->runs, R, &pr);
      s = [[GBStream alloc] initWithQueue:new_queue(depth) depth:depth
                                   encode:^(id<MTLCommandBuffer> cb, uint64_t k) {
                                      if (k & 1)
                                         encode_light(cl, cb, k);
                                      else
                                         encode_render(rl, cb, k);
                                   }
                                     done:nil];
      stream_run(s, false, gb_now_ns(), W, o->runs, R, &pi);
      struct gb_result r;
      gb_result_begin(&r, o, GB_MODE_QUEUE, depth,
                      (const char *const[]){"compute=compute.light", "render=render.light:tri", NULL});
      gb_result_run_info(&r, o->warmup_ms, o->runs, o->run_ms);
      struct gb_samples s3[3] = {0};
      gb_pass_rate(&pc, &s3[0]);
      gb_pass_rate(&pr, &s3[1]);
      gb_pass_rate(&pi, &s3[2]);
      if (pc.failed || pr.failed || pi.failed || !s3[0].n || !s3[1].n || !s3[2].n) {
         gb_result_finish(&r, "fail", NULL, "command buffer error or no completions");
      } else {
         gb_result_metric(&r, "us_per_submit", "us", true, &s3[2], true);
         gb_result_metric(&r, "latency_us", "us", true, &pi.latency, false);
         gb_result_metric(&r, "compute_only_us", "us", true, &s3[0], true);
         gb_result_metric(&r, "render_only_us", "us", true, &s3[1], true);
         gb_result_metric1(&r, "switch_us", "us", true,
                           gb_median(&s3[2]) - 0.5 * (gb_median(&s3[0]) + gb_median(&s3[1])));
         gb_result_finish(&r, "ok", "us_per_submit", NULL);
      }
      for (int i = 0; i < 3; i++)
         gb_samples_free(&s3[i]);
      gb_pass_free(&pc);
      gb_pass_free(&pr);
      gb_pass_free(&pi);
      return 0;
   }
   gb_result_simple(o, GB_MODE_QUEUE, 1, NULL, "fail", "mode must be queues or interleave");
   return 1;
}

/* ---- sync.signal ---- */
static int
run_sync(const struct gb_opts *o)
{
   static const char *const known[] = {"kind", "sema", NULL};
   if (!gb_check_params(o, known)) {
      gb_result_simple(o, GB_MODE_QUEUE, 1, NULL, "fail", "unknown parameter");
      return 1;
   }
   ctx_init();
   const char *kind = gb_param(o, "kind", "host");
   const uint64_t W = (uint64_t)o->warmup_ms * 1000000ull, R = (uint64_t)o->run_ms * 1000000ull;
   GBState *cl = light_state();

   if (!strcmp(kind, "host")) {
      id<MTLCommandQueue> q = new_queue(1);
      id<MTLSharedEvent> ev = [g_dev newSharedEvent];
      struct gb_samples lat = {0}, base = {0};
      uint64_t v = 0;
      bool bad = false;
      for (int phase = 0; phase < 2 && !bad; phase++) {
         uint64_t t0 = gb_now_ns(), tm0 = t0 + W, t_end = tm0 + (uint64_t)o->runs * R;
         while (gb_now_ns() < t_end) {
            @autoreleasepool {
               v++;
               id<MTLCommandBuffer> cb = new_cb(q);
               if (phase == 1)
                  [cb encodeWaitForEvent:ev value:v];
               encode_light(cl, cb, v);
               uint64_t a;
               if (phase == 0) {
                  a = gb_now_ns();
                  [cb commit];
               } else {
                  [cb commit];
                  gb_spin_ns(GB_HOST_SIGNAL_DELAY_NS);
                  a = gb_now_ns();
                  ev.signaledValue = v;
               }
               [cb waitUntilCompleted];
               uint64_t b = gb_now_ns();
               if (!cb_ok(cb)) {
                  bad = true;
                  break;
               }
               if (a >= tm0)
                  gb_samples_push(phase ? &lat : &base, (b - a) / 1e3);
            }
         }
      }
      struct gb_result r;
      gb_result_begin(&r, o, GB_MODE_QUEUE, 1, (const char *const[]){"work=compute.light", NULL});
      gb_result_run_info(&r, o->warmup_ms, o->runs, o->run_ms);
      if (bad || !lat.n) {
         gb_result_finish(&r, "fail", NULL, "command buffer error");
      } else {
         gb_result_metric(&r, "latency_us", "us", true, &lat, false);
         gb_result_metric(&r, "base_latency_us", "us", true, &base, false);
         gb_result_metric1(&r, "added_us", "us", true, gb_median(&lat) - gb_median(&base));
         gb_result_end_metrics(&r);
         gb_json_str(&r.j, "metal_sync", "MTLSharedEvent");
         gb_result_finish(&r, "ok", "latency_us", NULL);
      }
      gb_samples_free(&lat);
      gb_samples_free(&base);
      return 0;
   }
   if (!strcmp(kind, "queue")) {
      const char *sema = gb_param(o, "sema", "timeline");
      if (strcmp(sema, "binary") && strcmp(sema, "timeline")) {
         gb_result_simple(o, GB_MODE_QUEUES, 2, NULL, "fail", "sema must be timeline or binary");
         return 1;
      }
      enum { RING = GB_PING_RING };
      id<MTLCommandQueue> qa = new_queue(RING), qb = new_queue(RING);
      id<MTLEvent> eS = [g_dev newEvent], eT = [g_dev newEvent];
      NSMutableArray *ring = [NSMutableArray arrayWithCapacity:RING];
      for (int i = 0; i < RING; i++)
         [ring addObject:[NSNull null]];
      uint64_t t0 = gb_now_ns(), tm0 = t0 + W, t_end = tm0 + (uint64_t)o->runs * R;
      uint64_t k = 0, seen = 0, win[GB_MAX_WIN] = {0};
      bool bad = false;
      for (;;) {
         @autoreleasepool {
            uint64_t now = gb_now_ns();
            if (k - seen >= RING || (now >= t_end && seen < k)) {
               id<MTLCommandBuffer> cb = ring[(seen + 1) % RING];
               [cb waitUntilCompleted];
               if (!cb_ok(cb)) {
                  bad = true;
                  break;
               }
               uint64_t t = gb_now_ns();
               if (t >= tm0 && t < t_end)
                  win[(t - tm0) / R]++;
               ring[(seen + 1) % RING] = [NSNull null];
               seen++;
               continue;
            }
            if (now >= t_end)
               break;
            k++;
            id<MTLCommandBuffer> a = new_cb(qa);
            [a encodeWaitForEvent:eT value:k - 1];
            encode_light(cl, a, k);
            [a encodeSignalEvent:eS value:k];
            [a commit];
            id<MTLCommandBuffer> b = new_cb(qb);
            [b encodeWaitForEvent:eS value:k];
            encode_light(cl, b, k);
            [b encodeSignalEvent:eT value:k];
            [b commit];
            ring[k % RING] = b;
         }
      }
      struct gb_result r;
      gb_result_begin(&r, o, GB_MODE_QUEUES, 2, (const char *const[]){"work=compute.light", NULL});
      gb_result_run_info(&r, o->warmup_ms, o->runs, o->run_ms);
      struct gb_samples hop = {0};
      for (int w = 0; w < o->runs; w++)
         if (win[w])
            gb_samples_push(&hop, R / 1e3 / (2.0 * win[w]));
      if (bad || !hop.n) {
         gb_result_finish(&r, "fail", NULL, "command buffer error");
      } else {
         gb_result_metric(&r, "us_per_hop", "us", true, &hop, true);
         gb_result_end_metrics(&r);
         gb_json_str(&r.j, "metal_sync", "MTLEvent");
         gb_result_finish(&r, "ok", "us_per_hop", NULL);
      }
      gb_samples_free(&hop);
      return 0;
   }
   gb_result_simple(o, GB_MODE_QUEUE, 1, NULL, "fail", "kind must be host or queue");
   return 1;
}

/* ---- idle.wake ---- */
static int
run_idle(const struct gb_opts *o)
{
   static const char *const known[] = {"gap_ms", NULL};
   if (!gb_check_params(o, known)) {
      gb_result_simple(o, GB_MODE_QUEUE, 1, NULL, "fail", "unknown parameter");
      return 1;
   }
   long gap = gb_param_int(o, "gap_ms", 20);
   if (gap < 0 || gap > 5000) {
      gb_result_simple(o, GB_MODE_QUEUE, 1, NULL, "fail", "gap_ms out of range");
      return 1;
   }
   int n = (int)(GB_IDLE_BUDGET_MS / (gap ? gap : 1));
   n = n < GB_IDLE_MIN_SAMPLES ? GB_IDLE_MIN_SAMPLES : n > GB_IDLE_MAX_SAMPLES ? GB_IDLE_MAX_SAMPLES : n;
   ctx_init();
   GBState *cl = light_state();
   id<MTLCommandQueue> q = new_queue(1);
   struct gb_samples lat = {0}, hot = {0};
   bool bad = false;
   uint64_t v = 0;
   for (int i = -2; i < n && !bad; i++) {
      @autoreleasepool {
         id<MTLCommandBuffer> cb = new_cb(q);
         encode_light(cl, cb, ++v);
         gb_sleep_until_ns(gb_now_ns() + (uint64_t)gap * 1000000ull);
         uint64_t a = gb_now_ns();
         [cb commit];
         [cb waitUntilCompleted];
         uint64_t b = gb_now_ns();
         id<MTLCommandBuffer> cb2 = new_cb(q);
         encode_light(cl, cb2, ++v);
         uint64_t c = gb_now_ns();
         [cb2 commit];
         [cb2 waitUntilCompleted];
         uint64_t d = gb_now_ns();
         if (!cb_ok(cb) || !cb_ok(cb2))
            bad = true;
         if (i >= 0) {
            gb_samples_push(&lat, (b - a) / 1e3);
            gb_samples_push(&hot, (d - c) / 1e3);
         }
      }
   }
   struct gb_result r;
   gb_result_begin(&r, o, GB_MODE_QUEUE, 1, (const char *const[]){"work=compute.light", NULL});
   if (bad || !lat.n) {
      gb_result_finish(&r, "fail", NULL, "command buffer error");
   } else {
      gb_result_metric(&r, "wake_latency_us", "us", true, &lat, false);
      gb_result_metric(&r, "awake_latency_us", "us", true, &hot, false);
      gb_result_metric1(&r, "wake_cost_us", "us", true, gb_median(&lat) - gb_median(&hot));
      gb_result_finish(&r, "ok", "wake_latency_us", NULL);
   }
   gb_samples_free(&lat);
   gb_samples_free(&hot);
   return 0;
}

/* ---- mem.buffer / mem.image ---- */
static int
run_mem(const struct gb_opts *o, bool image)
{
   static const char *const kb[] = {"size", NULL}, *const ki[] = {"dim", NULL};
   if (!gb_check_params(o, image ? ki : kb)) {
      gb_result_simple(o, GB_MODE_QUEUE, 1, NULL, "fail", "unknown parameter");
      return 1;
   }
   long size = gb_param_int(o, "size", 1 << 20);
   long dim = gb_param_int(o, "dim", 1024);
   if (size < 4096 || size > (1l << 30) || dim < 16 || dim > 16384) {
      gb_result_simple(o, GB_MODE_QUEUE, 1, NULL, "fail", "size/dim out of range");
      return 1;
   }
   ctx_init();
   const uint64_t W = (uint64_t)o->warmup_ms * 1000000ull, R = (uint64_t)o->run_ms * 1000000ull;
   struct gb_samples s_alloc = {0}, s_map = {0}, s_touch = {0}, s_free = {0}, s_cycle = {0};
   id<MTLCommandQueue> q = new_queue(1);
   bool bad = false;

   uint64_t t0 = gb_now_ns(), tm0 = t0 + W, t_end = tm0 + (uint64_t)o->runs * R;
   while (gb_now_ns() < t_end) {
      @autoreleasepool {
         uint64_t a = gb_now_ns();
         bool m = a >= tm0;
         if (!image) {
            id<MTLBuffer> b = [g_dev newBufferWithLength:size options:SHARED];
            uint64_t t1 = gb_now_ns();
            void *p = b.contents;
            uint64_t t2 = gb_now_ns();
            for (long off = 0; off < size; off += GB_TOUCH_STRIDE)
               ((volatile uint32_t *)p)[off / 4] = (uint32_t)off;
            uint64_t t3 = gb_now_ns();
            b = nil;
            uint64_t t4 = gb_now_ns();
            if (m) {
               gb_samples_push(&s_alloc, (t1 - a) / 1e3);
               gb_samples_push(&s_map, (t2 - t1) / 1e3);
               gb_samples_push(&s_touch, (t3 - t2) / 1e3);
               gb_samples_push(&s_free, (t4 - t3) / 1e3);
            }
         } else {
            id<MTLTexture> t = tex((uint32_t)dim, (uint32_t)dim, MTLTextureUsageRenderTarget);
            uint64_t t1 = gb_now_ns();
            if (!t)
               bad = true;
            t = nil;
            uint64_t t2 = gb_now_ns();
            if (m) {
               gb_samples_push(&s_alloc, (t1 - a) / 1e3);
               gb_samples_push(&s_free, (t2 - t1) / 1e3);
            }
         }
      }
   }

   t0 = gb_now_ns(), tm0 = t0 + W, t_end = tm0 + (uint64_t)o->runs * R;
   while (!bad && gb_now_ns() < t_end) {
      @autoreleasepool {
         uint64_t a = gb_now_ns();
         id<MTLCommandBuffer> cb = new_cb(q);
         if (!image) {
            id<MTLBuffer> b = [g_dev newBufferWithLength:size options:PRIVATE];
            id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
            [e fillBuffer:b range:NSMakeRange(0, size) value:0];
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            b = nil;
         } else {
            id<MTLTexture> t = tex((uint32_t)dim, (uint32_t)dim, MTLTextureUsageRenderTarget);
            id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:pass_desc(t)];
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            t = nil;
         }
         if (!cb_ok(cb))
            bad = true;
         cb = nil;
         uint64_t z = gb_now_ns();
         if (a >= tm0)
            gb_samples_push(&s_cycle, (z - a) / 1e3);
      }
   }

   struct gb_result r;
   gb_result_begin(&r, o, GB_MODE_QUEUE, 1, NULL);
   gb_result_run_info(&r, o->warmup_ms, o->runs, o->run_ms);
   if (bad) {
      gb_result_finish(&r, "fail", NULL, "command buffer error");
   } else {
      gb_result_metric(&r, "alloc_us", "us", true, &s_alloc, false);
      gb_result_metric(&r, "map_us", "us", true, &s_map, false);
      gb_result_metric(&r, "touch_us", "us", true, &s_touch, false);
      gb_result_metric(&r, "free_us", "us", true, &s_free, false);
      gb_result_metric(&r, "cycle_us", "us", true, &s_cycle, false);
      gb_result_finish(&r, "ok", "cycle_us", NULL);
   }
   gb_samples_free(&s_alloc);
   gb_samples_free(&s_map);
   gb_samples_free(&s_touch);
   gb_samples_free(&s_free);
   gb_samples_free(&s_cycle);
   return 0;
}

/* ======================= native code dump (FAIRNESS.md) ======================= */

/* --dump-archive DIR: one binary archive per suite pipeline, serialized by
 * this machine's own Metal compiler. tools/fairness decodes them. */
static int
dump_archives(const char *dir)
{
   ctx_init();
   [[NSFileManager defaultManager] createDirectoryAtPath:[NSString stringWithUTF8String:dir]
                             withIntermediateDirectories:YES
                                              attributes:nil
                                                   error:nil];
   struct { const char *name, *cs, *vs, *fs; bool blend; } pl[] = {
      {"light", "light_main", NULL, NULL, false},
      {"alu", "alu_main", NULL, NULL, false},
      {"bw", "bw_main", NULL, NULL, false},
      {"fs_color", NULL, "fs_vert", "color_frag", false},
      {"fs_color_blend", NULL, "fs_vert", "color_frag", true},
      {"geom_color", NULL, "geom_vert", "color_frag", false},
      {"tvb_color", NULL, "tvb_vert", "color_frag", false},
   };
   int bad = 0;
   for (unsigned i = 0; i < sizeof(pl) / sizeof(pl[0]); i++) {
      @autoreleasepool {
         NSError *err = nil;
         MTLBinaryArchiveDescriptor *ad = [MTLBinaryArchiveDescriptor new];
         id<MTLBinaryArchive> ar = [g_dev newBinaryArchiveWithDescriptor:ad error:&err];
         BOOL ok;
         if (pl[i].cs) {
            MTLComputePipelineDescriptor *cd = [MTLComputePipelineDescriptor new];
            cd.computeFunction = [g_lib newFunctionWithName:[NSString stringWithUTF8String:pl[i].cs]];
            ok = [ar addComputePipelineFunctionsWithDescriptor:cd error:&err];
         } else {
            MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
            d.vertexFunction = [g_lib newFunctionWithName:[NSString stringWithUTF8String:pl[i].vs]];
            d.fragmentFunction = [g_lib newFunctionWithName:[NSString stringWithUTF8String:pl[i].fs]];
            d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
            if (pl[i].blend) {
               MTLRenderPipelineColorAttachmentDescriptor *c = d.colorAttachments[0];
               c.blendingEnabled = YES;
               c.sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
               c.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
               c.sourceAlphaBlendFactor = MTLBlendFactorOne;
               c.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
            }
            ok = [ar addRenderPipelineFunctionsWithDescriptor:d error:&err];
         }
         NSString *path = [NSString stringWithFormat:@"%s/%s.bin", dir, pl[i].name];
         if (!ok || ![ar serializeToURL:[NSURL fileURLWithPath:path] error:&err]) {
            fprintf(stderr, "%s: %s\n", pl[i].name, err.localizedDescription.UTF8String);
            bad++;
         } else
            printf("%s\n", path.UTF8String);
      }
   }
   return bad ? 1 : 0;
}

/* ======================= 90%-coverage Wave-1 tests ======================= */

static id<MTLTexture>
tex_ex_opt(uint32_t w, uint32_t h, MTLPixelFormat fmt, NSUInteger samples, MTLStorageMode sm,
           MTLTextureUsage usage, bool tracked)
{
   MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:w height:h mipmapped:NO];
   if (samples > 1) {
      d.textureType = MTLTextureType2DMultisample;
      d.sampleCount = samples;
   }
   d.storageMode = sm;
   d.usage = usage;
   d.hazardTrackingMode = tracked ? MTLHazardTrackingModeTracked : MTLHazardTrackingModeUntracked;
   id<MTLTexture> t = [g_dev newTextureWithDescriptor:d];
   if (!t)
      gb_die("texture %ux%u (samples=%lu) failed", w, h, (unsigned long)samples);
   return t;
}

static id<MTLTexture>
tex_ex(uint32_t w, uint32_t h, MTLPixelFormat fmt, NSUInteger samples, MTLStorageMode sm, MTLTextureUsage usage)
{
   return tex_ex_opt(w, h, fmt, samples, sm, usage, false);
}

static id<MTLComputePipelineState>
cpipe_const_u32(const char *fn, NSUInteger idx, uint32_t val)
{
   NSError *err = nil;
   MTLFunctionConstantValues *fc = [MTLFunctionConstantValues new];
   [fc setConstantValue:&val type:MTLDataTypeUInt atIndex:idx];
   id<MTLFunction> f = [g_lib newFunctionWithName:[NSString stringWithUTF8String:fn] constantValues:fc error:&err];
   if (!f)
      gb_die("function %s const failed: %s", fn, err.localizedDescription.UTF8String);
   id<MTLComputePipelineState> p = [g_dev newComputePipelineStateWithFunction:f error:&err];
   if (!p)
      gb_die("compute pipeline %s: %s", fn, err.localizedDescription.UTF8String);
   return p;
}

/* ---- 1. compute.uber ---- */

@interface GBUberState : NSObject
@property(nonatomic) enum gb_uber_kind kind;
@property(nonatomic, strong) id<MTLComputePipelineState> cp;
@property(nonatomic, strong) id<MTLBuffer> inBuf, outBuf;
@property(nonatomic) uint32_t *ref;
@property(nonatomic) uint32_t refCrc;
@end
@implementation GBUberState
- (void)dealloc { free(_ref); }
@end

static GBUberState *
uber_make_state(enum gb_uber_kind kind)
{
   GBUberState *st = [GBUberState new];
   st.kind = kind;
   size_t out_bytes = (size_t)GB_UBER_THREADS * sizeof(uint32_t);
   st.outBuf = buf(out_bytes, false);
   uint32_t *ilp_cpu = NULL;
   if (kind == GB_UBER_ILP) {
      size_t in_bytes = (size_t)GB_UBER_ILP_WORDS * sizeof(uint32_t);
      ilp_cpu = malloc(in_bytes);
      gb_uber_fill_ilp_input(ilp_cpu, GB_UBER_ILP_WORDS);
      st.inBuf = buf(in_bytes, false);
      mtl_buf_upload(st.inBuf, ilp_cpu, in_bytes);
      st.cp = cpipe("uber_ilp_main");
   } else {
      const char *fn = kind == GB_UBER_DIV ? "uber_div_main"
                       : kind == GB_UBER_UNI ? "uber_uni_main" : "uber_sram_main";
      st.cp = cpipe(fn);
   }
   st.ref = malloc(out_bytes);
   st.refCrc = gb_uber_ref(kind, ilp_cpu, st.ref, GB_UBER_THREADS);
   free(ilp_cpu);
   return st;
}

static id
uber_setup(const struct gb_opts *o, char *err, size_t n)
{
   const char *kind = gb_param(o, "kind", "divergent");
   if (!strcmp(kind, "divergent")) return uber_make_state(GB_UBER_DIV);
   if (!strcmp(kind, "uniform"))   return uber_make_state(GB_UBER_UNI);
   if (!strcmp(kind, "ilp"))       return uber_make_state(GB_UBER_ILP);
   snprintf(err, n, "kind must be divergent, uniform or ilp");
   return nil;
}

static void
uber_encode(id state, id<MTLCommandBuffer> cb, uint64_t k)
{
   (void)k;
   GBUberState *st = state;
   id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
   [e setComputePipelineState:st.cp];
   struct { uint32_t a, b; } pc = {
      GB_UBER_SEED,
      st.kind == GB_UBER_ILP ? (GB_UBER_ILP_WORDS - 1u) : GB_UBER_ITERS,
   };
   if (st.kind == GB_UBER_ILP) {
      [e setBuffer:st.inBuf offset:0 atIndex:0];
      [e setBuffer:st.outBuf offset:0 atIndex:1];
      [e setBytes:&pc length:sizeof(pc) atIndex:2];
   } else {
      [e setBuffer:st.outBuf offset:0 atIndex:0];
      [e setBytes:&pc length:sizeof(pc) atIndex:1];
   }
   [e dispatchThreadgroups:MTLSizeMake(GB_UBER_GROUPS, 1, 1)
     threadsPerThreadgroup:MTLSizeMake(GB_UBER_LOCAL, 1, 1)];
   [e endEncoding];
}

static void
uber_derive(const struct gb_opts *o, struct gb_result *r, const struct gb_samples *us)
{
   (void)o;
   gb_derive_rate(r, "mthreads_s", "Mthreads/s", us, (double)GB_UBER_THREADS);
}

static void
uber_check(id state, struct gb_check *chk)
{
   GBUberState *st = state;
   uint32_t *got = malloc((size_t)GB_UBER_THREADS * sizeof(uint32_t));
   mtl_buf_readback(st.outBuf, got, (size_t)GB_UBER_THREADS * sizeof(uint32_t));
   gb_check_words(chk, got, st.ref, st.refCrc, GB_UBER_THREADS);
   free(got);
}

static const char *const uber_params[] = {"kind", NULL};
static const struct mtest t_compute_uber = {
   .name = "compute.uber", .known = uber_params, .depths = {1, 4}, .nd = 2,
   .setup = uber_setup, .encode = uber_encode, .derive = uber_derive, .check = uber_check,
};

/* ---- 2. compute.conv2d ---- */

@interface GBConvState : NSObject
@property(nonatomic) uint32_t w, h;
@property(nonatomic, strong) id<MTLComputePipelineState> ph, pv;
@property(nonatomic, strong) id<MTLBuffer> inBuf, midBuf, outBuf;
@property(nonatomic) uint32_t *ref;
@property(nonatomic) uint32_t refCrc;
@end
@implementation GBConvState
- (void)dealloc { free(_ref); }
@end

static id
conv_setup(const struct gb_opts *o, char *err, size_t n)
{
   const char *kind = gb_param(o, "kind", "gaussian");
   bool bilateral = !strcmp(kind, "bilateral");
   if (!bilateral && strcmp(kind, "gaussian")) {
      snprintf(err, n, "kind must be gaussian or bilateral");
      return nil;
   }
   uint32_t w = 0, h = 0;
   if (!parse_res(gb_param(o, "res", "1080p"), &w, &h)) {
      snprintf(err, n, "res must be 720p, 1080p, 1440p or 2160p");
      return nil;
   }
   GBConvState *st = [GBConvState new];
   st.w = w; st.h = h;
   size_t bytes = (size_t)w * h * sizeof(uint32_t);
   uint32_t *in_cpu = malloc(bytes);
   gb_conv2d_fill_input(in_cpu, w, h);
   st.ref = malloc(bytes);
   st.refCrc = gb_conv2d_ref(bilateral, in_cpu, st.ref, w, h);
   st.inBuf = buf(bytes, false);
   st.midBuf = buf(bytes, false);
   st.outBuf = buf(bytes, false);
   mtl_buf_upload(st.inBuf, in_cpu, bytes);
   free(in_cpu);
   st.ph = cpipe_const_u32("conv2d_h_main", 10, bilateral ? 1u : 0u);
   st.pv = cpipe_const_u32("conv2d_v_main", 10, bilateral ? 1u : 0u);
   return st;
}

static void
conv_encode(id state, id<MTLCommandBuffer> cb, uint64_t k)
{
   (void)k;
   GBConvState *st = state;
   struct { int32_t w, h; } pc = {(int32_t)st.w, (int32_t)st.h};
   MTLSize tg = MTLSizeMake((st.w + GB_CONV_LOCAL - 1u) / GB_CONV_LOCAL,
                            (st.h + GB_CONV_LOCAL - 1u) / GB_CONV_LOCAL, 1);
   MTLSize loc = MTLSizeMake(GB_CONV_LOCAL, GB_CONV_LOCAL, 1);

   id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
   [e setComputePipelineState:st.ph];
   [e setBuffer:st.inBuf offset:0 atIndex:0];
   [e setBuffer:st.midBuf offset:0 atIndex:1];
   [e setBytes:&pc length:sizeof(pc) atIndex:2];
   [e dispatchThreadgroups:tg threadsPerThreadgroup:loc];
   [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
   [e setComputePipelineState:st.pv];
   [e setBuffer:st.midBuf offset:0 atIndex:0];
   [e setBuffer:st.outBuf offset:0 atIndex:1];
   [e setBytes:&pc length:sizeof(pc) atIndex:2];
   [e dispatchThreadgroups:tg threadsPerThreadgroup:loc];
   [e endEncoding];
}

static void
conv_derive(const struct gb_opts *o, struct gb_result *r, const struct gb_samples *us)
{
   uint32_t w = 1920, h = 1080;
   parse_res(gb_param(o, "res", "1080p"), &w, &h);
   gb_derive_rate(r, "mpix_s", "Mpix/s", us, (double)w * h);
}

static void
conv_check(id state, struct gb_check *chk)
{
   GBConvState *st = state;
   size_t count = (size_t)st.w * st.h;
   uint32_t *got = malloc(count * sizeof(uint32_t));
   mtl_buf_readback(st.outBuf, got, count * sizeof(uint32_t));
   gb_check_words(chk, got, st.ref, st.refCrc, count);
   free(got);
}

static const char *const conv_params[] = {"kind", "res", NULL};
static const struct mtest t_compute_conv2d = {
   .name = "compute.conv2d", .known = conv_params, .depths = {1, 4}, .nd = 2,
   .setup = conv_setup, .encode = conv_encode, .derive = conv_derive, .check = conv_check,
};

/* ---- 3. compute.stereo ---- */

@interface GBStereoState : NSObject
@property(nonatomic) uint32_t disp;
@property(nonatomic, strong) id<MTLComputePipelineState> cp;
@property(nonatomic, strong) id<MTLBuffer> leftBuf, rightBuf, outBuf;
@property(nonatomic) uint32_t *ref;
@property(nonatomic) uint32_t refCrc;
@end
@implementation GBStereoState
- (void)dealloc { free(_ref); }
@end

static id
stereo_setup(const struct gb_opts *o, char *err, size_t n)
{
   long disp = gb_param_int(o, "disp", 64);
   if (disp < 8 || disp > 128) {
      snprintf(err, n, "disp must be 8..128");
      return nil;
   }
   GBStereoState *st = [GBStereoState new];
   st.disp = (uint32_t)disp;
   size_t in_bytes = (size_t)GB_STEREO_PITCH * GB_STEREO_H;
   size_t out_words = (size_t)GB_STEREO_PITCH * GB_STEREO_H;
   size_t out_bytes = out_words * sizeof(uint32_t);
   uint32_t *l_cpu = calloc(1, in_bytes);
   uint32_t *r_cpu = calloc(1, in_bytes);
   gb_stereo_fill_inputs(l_cpu, r_cpu, st.disp);
   st.ref = calloc(out_words, sizeof(uint32_t));
   st.refCrc = gb_stereo_ref(l_cpu, r_cpu, st.disp, st.ref);

   st.leftBuf = buf(in_bytes, false);
   st.rightBuf = buf(in_bytes, false);
   st.outBuf = buf(out_bytes, false);
   mtl_buf_upload(st.leftBuf, l_cpu, in_bytes);
   mtl_buf_upload(st.rightBuf, r_cpu, in_bytes);
   free(l_cpu);
   free(r_cpu);

   /* Zero output padding columns once so CRC matches CPU reference. */
   id<MTLCommandQueue> q = [g_dev newCommandQueue];
   id<MTLCommandBuffer> cb = [q commandBuffer];
   id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
   [b fillBuffer:st.outBuf range:NSMakeRange(0, out_bytes) value:0];
   [b endEncoding];
   [cb commit];
   [cb waitUntilCompleted];

   st.cp = cpipe("stereo_main");
   return st;
}

static void
stereo_encode(id state, id<MTLCommandBuffer> cb, uint64_t k)
{
   (void)k;
   GBStereoState *st = state;
   struct { int32_t w, h, pitch, disp; } pc = {
      (int32_t)GB_STEREO_W, (int32_t)GB_STEREO_H, (int32_t)GB_STEREO_PITCH, (int32_t)st.disp
   };
   id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
   [e setComputePipelineState:st.cp];
   [e setBuffer:st.leftBuf offset:0 atIndex:0];
   [e setBuffer:st.rightBuf offset:0 atIndex:1];
   [e setBuffer:st.outBuf offset:0 atIndex:2];
   [e setBytes:&pc length:sizeof(pc) atIndex:3];
   [e dispatchThreadgroups:MTLSizeMake((GB_STEREO_W + GB_STEREO_LOCAL - 1u) / GB_STEREO_LOCAL,
                                       (GB_STEREO_H + GB_STEREO_LOCAL - 1u) / GB_STEREO_LOCAL, 1)
     threadsPerThreadgroup:MTLSizeMake(GB_STEREO_LOCAL, GB_STEREO_LOCAL, 1)];
   [e endEncoding];
}

static void
stereo_derive(const struct gb_opts *o, struct gb_result *r, const struct gb_samples *us)
{
   long disp = gb_param_int(o, "disp", 64);
   gb_derive_rate(r, "mde_s", "Mdisp/s", us, (double)GB_STEREO_W * GB_STEREO_H * (double)disp);
}

static void
stereo_check(id state, struct gb_check *chk)
{
   GBStereoState *st = state;
   size_t count = (size_t)GB_STEREO_PITCH * GB_STEREO_H;
   uint32_t *got = malloc(count * sizeof(uint32_t));
   mtl_buf_readback(st.outBuf, got, count * sizeof(uint32_t));
   gb_check_words(chk, got, st.ref, st.refCrc, count);
   free(got);
}

static const char *const stereo_params[] = {"disp", NULL};
static const struct mtest t_compute_stereo = {
   .name = "compute.stereo", .known = stereo_params, .depths = {1, 2}, .nd = 2,
   .setup = stereo_setup, .encode = stereo_encode, .derive = stereo_derive, .check = stereo_check,
};

/* ---- 4. compute.edge ---- */

@interface GBEdgeState : NSObject
@property(nonatomic) uint32_t w, h;
@property(nonatomic) BOOL harris;
@property(nonatomic, strong) id<MTLComputePipelineState> p1, p2, p3;
@property(nonatomic, strong) id<MTLBuffer> inBuf, gradBuf, magBuf, respBuf, outBuf, cntBuf;
@property(nonatomic) uint32_t *ref;
@property(nonatomic) uint32_t refCrc, refCorners;
@end
@implementation GBEdgeState
- (void)dealloc { free(_ref); }
@end

static id
edge_setup(const struct gb_opts *o, char *err, size_t n)
{
   const char *kind = gb_param(o, "kind", "sobel");
   bool harris = !strcmp(kind, "harris");
   if (!harris && strcmp(kind, "sobel")) {
      snprintf(err, n, "kind must be sobel or harris");
      return nil;
   }
   uint32_t w = 0, h = 0;
   if (!parse_res(gb_param(o, "res", "1080p"), &w, &h)) {
      snprintf(err, n, "res must be 720p, 1080p, 1440p or 2160p");
      return nil;
   }
   GBEdgeState *st = [GBEdgeState new];
   st.w = w; st.h = h; st.harris = harris;
   size_t bytes = (size_t)w * h * sizeof(uint32_t);
   uint32_t *in_cpu = malloc(bytes);
   gb_edge_fill_input(in_cpu, w, h);
   st.ref = malloc(bytes);
   uint32_t ref_corners = 0;
   st.refCrc = gb_edge_ref(harris, in_cpu, st.ref, &ref_corners, w, h);
   st.refCorners = ref_corners;

   st.inBuf = buf(bytes, false);
   st.gradBuf = buf(bytes, false);
   st.magBuf = buf(bytes, false);
   st.outBuf = buf(bytes, false);
   mtl_buf_upload(st.inBuf, in_cpu, bytes);
   free(in_cpu);

   st.p1 = cpipe("edge_sobel_main");
   if (!harris) {
      st.p2 = cpipe("edge_nms_main");
   } else {
      st.respBuf = buf(bytes, false);
      st.cntBuf = buf_tracked(64, false);
      st.p2 = cpipe("edge_harris_resp_main");
      st.p3 = cpipe("edge_harris_nms_main");
   }
   return st;
}

static void
edge_encode(id state, id<MTLCommandBuffer> cb, uint64_t k)
{
   (void)k;
   GBEdgeState *st = state;
   struct { int32_t w, h; } pc = {(int32_t)st.w, (int32_t)st.h};
   MTLSize tg = MTLSizeMake((st.w + GB_EDGE_LOCAL - 1u) / GB_EDGE_LOCAL,
                            (st.h + GB_EDGE_LOCAL - 1u) / GB_EDGE_LOCAL, 1);
   MTLSize loc = MTLSizeMake(GB_EDGE_LOCAL, GB_EDGE_LOCAL, 1);

   if (st.harris) {
      id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
      [b fillBuffer:st.cntBuf range:NSMakeRange(0, 4) value:0];
      [b endEncoding];
   }
   id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
   [e setComputePipelineState:st.p1];
   [e setBuffer:st.inBuf offset:0 atIndex:0];
   [e setBuffer:st.gradBuf offset:0 atIndex:1];
   [e setBuffer:st.magBuf offset:0 atIndex:2];
   [e setBytes:&pc length:sizeof(pc) atIndex:3];
   [e dispatchThreadgroups:tg threadsPerThreadgroup:loc];
   [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

   if (!st.harris) {
      [e setComputePipelineState:st.p2];
      [e setBuffer:st.gradBuf offset:0 atIndex:0];
      [e setBuffer:st.magBuf offset:0 atIndex:1];
      [e setBuffer:st.outBuf offset:0 atIndex:2];
      [e setBytes:&pc length:sizeof(pc) atIndex:3];
      [e dispatchThreadgroups:tg threadsPerThreadgroup:loc];
   } else {
      [e setComputePipelineState:st.p2];
      [e setBuffer:st.gradBuf offset:0 atIndex:0];
      [e setBuffer:st.respBuf offset:0 atIndex:1];
      [e setBytes:&pc length:sizeof(pc) atIndex:2];
      [e dispatchThreadgroups:tg threadsPerThreadgroup:loc];
      [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
      [e setComputePipelineState:st.p3];
      [e setBuffer:st.respBuf offset:0 atIndex:0];
      [e setBuffer:st.outBuf offset:0 atIndex:1];
      [e setBuffer:st.cntBuf offset:0 atIndex:2];
      [e setBytes:&pc length:sizeof(pc) atIndex:3];
      [e dispatchThreadgroups:tg threadsPerThreadgroup:loc];
   }
   [e endEncoding];
}

static void
edge_derive(const struct gb_opts *o, struct gb_result *r, const struct gb_samples *us)
{
   uint32_t w = 1920, h = 1080;
   parse_res(gb_param(o, "res", "1080p"), &w, &h);
   gb_derive_rate(r, "mpix_s", "Mpix/s", us, (double)w * h);
}

static void
edge_check(id state, struct gb_check *chk)
{
   GBEdgeState *st = state;
   size_t count = (size_t)st.w * st.h;
   uint32_t *got = malloc(count * sizeof(uint32_t));
   mtl_buf_readback(st.outBuf, got, count * sizeof(uint32_t));
   gb_check_words(chk, got, st.ref, st.refCrc, count);
   free(got);
   if (st.harris && chk->valid) {
      uint32_t cnt = 0;
      mtl_buf_readback(st.cntBuf, &cnt, sizeof(cnt));
      if (cnt != st.refCorners) {
         gb_log("harris corner count mismatch: got %u want %u", cnt, st.refCorners);
         chk->valid = false;
      }
   }
}

static const char *const edge_params[] = {"kind", "res", NULL};
static const struct mtest t_compute_edge = {
   .name = "compute.edge", .known = edge_params, .depths = {1, 4}, .nd = 2,
   .setup = edge_setup, .encode = edge_encode, .derive = edge_derive, .check = edge_check,
};

/* ---- 5. render.deferred ---- */

@interface GBDeferredState : NSObject
@property(nonatomic) uint32_t w, h, msaa;
@property(nonatomic) BOOL tile;
@property(nonatomic, strong) id<MTLTexture> g0, g1, g2, g3, depthTex, finalTex, finalMs;
@property(nonatomic, strong) id<MTLRenderPipelineState> pGeom, pLight;
@property(nonatomic, strong) id<MTLDepthStencilState> dsLess, dsNone;
@end
@implementation GBDeferredState
@end

static GBDeferredState *
deferred_make_state(uint32_t w, uint32_t h, uint32_t msaa, bool tile)
{
   GBDeferredState *st = [GBDeferredState new];
   st.w = w; st.h = h; st.msaa = msaa; st.tile = tile;
   MTLStorageMode gsm = tile ? MTLStorageModeMemoryless : MTLStorageModePrivate;
   MTLTextureUsage gusage = tile ? MTLTextureUsageRenderTarget
                                 : (MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead);
   bool gtrack = !tile;
   st.g0 = tex_ex_opt(w, h, MTLPixelFormatRGBA8Unorm, msaa, gsm, gusage, gtrack);
   st.g1 = tex_ex_opt(w, h, MTLPixelFormatRGBA16Float, msaa, gsm, gusage, gtrack);
   st.g2 = tex_ex_opt(w, h, MTLPixelFormatRGBA8Unorm, msaa, gsm, gusage, gtrack);
   st.g3 = tex_ex_opt(w, h, MTLPixelFormatR32Float, msaa, gsm, gusage, gtrack);
   st.depthTex = tex_ex(w, h, MTLPixelFormatDepth32Float, msaa, MTLStorageModeMemoryless, MTLTextureUsageRenderTarget);
   st.finalTex = tex_ex(w, h, MTLPixelFormatRGBA8Unorm, 1, MTLStorageModePrivate,
                        MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead);
   if (tile && msaa == 4u)
      st.finalMs = tex_ex(w, h, MTLPixelFormatRGBA8Unorm, msaa, MTLStorageModeMemoryless, MTLTextureUsageRenderTarget);

   MTLDepthStencilDescriptor *dsd = [MTLDepthStencilDescriptor new];
   dsd.depthCompareFunction = MTLCompareFunctionLess;
   dsd.depthWriteEnabled = YES;
   st.dsLess = [g_dev newDepthStencilStateWithDescriptor:dsd];
   dsd.depthCompareFunction = MTLCompareFunctionAlways;
   dsd.depthWriteEnabled = NO;
   st.dsNone = [g_dev newDepthStencilStateWithDescriptor:dsd];

   NSError *err = nil;
   MTLRenderPipelineDescriptor *gd = [MTLRenderPipelineDescriptor new];
   gd.vertexFunction = [g_lib newFunctionWithName:@"deferred_geom_vert"];
   gd.fragmentFunction = [g_lib newFunctionWithName:@"deferred_geom_frag"];
   gd.rasterSampleCount = msaa;
   gd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
   gd.colorAttachments[1].pixelFormat = MTLPixelFormatRGBA16Float;
   gd.colorAttachments[2].pixelFormat = MTLPixelFormatRGBA8Unorm;
   gd.colorAttachments[3].pixelFormat = MTLPixelFormatR32Float;
   if (tile) {
      gd.colorAttachments[4].pixelFormat = MTLPixelFormatRGBA8Unorm;
      gd.colorAttachments[4].writeMask = MTLColorWriteMaskNone;
   }
   gd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
   st.pGeom = [g_dev newRenderPipelineStateWithDescriptor:gd error:&err];
   if (!st.pGeom)
      gb_die("deferred geom pipeline failed: %s", err.localizedDescription.UTF8String);

   MTLRenderPipelineDescriptor *ld = [MTLRenderPipelineDescriptor new];
   ld.vertexFunction = [g_lib newFunctionWithName:@"fs_vert"];
   if (tile) {
      ld.fragmentFunction = [g_lib newFunctionWithName:(msaa == 4u ? @"deferred_tile_msaa_frag" : @"deferred_tile_frag")];
      ld.rasterSampleCount = msaa;
      ld.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
      ld.colorAttachments[1].pixelFormat = MTLPixelFormatRGBA16Float;
      ld.colorAttachments[2].pixelFormat = MTLPixelFormatRGBA8Unorm;
      ld.colorAttachments[3].pixelFormat = MTLPixelFormatR32Float;
      for (int i = 0; i < 4; i++)
         ld.colorAttachments[i].writeMask = MTLColorWriteMaskNone;
      ld.colorAttachments[4].pixelFormat = MTLPixelFormatRGBA8Unorm;
      ld.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
   } else {
      ld.fragmentFunction = [g_lib newFunctionWithName:(msaa == 4u ? @"deferred_dram_msaa_frag" : @"deferred_dram_frag")];
      ld.rasterSampleCount = 1;
      ld.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
   }
   st.pLight = [g_dev newRenderPipelineStateWithDescriptor:ld error:&err];
   if (!st.pLight)
      gb_die("deferred light pipeline failed: %s", err.localizedDescription.UTF8String);
   return st;
}

static id
deferred_setup(const struct gb_opts *o, char *err, size_t n)
{
   const char *mode = gb_param(o, "mode", "tile");
   bool tile = !strcmp(mode, "tile");
   if (!tile && strcmp(mode, "dram")) {
      snprintf(err, n, "mode must be tile or dram");
      return nil;
   }
   uint32_t w = 0, h = 0;
   if (!parse_res(gb_param(o, "res", "1080p"), &w, &h)) {
      snprintf(err, n, "res must be 720p, 1080p, 1440p or 2160p");
      return nil;
   }
   long msaa = gb_param_int(o, "msaa", 1);
   if (msaa != 1 && msaa != 4) {
      snprintf(err, n, "msaa must be 1 or 4");
      return nil;
   }
   return deferred_make_state(w, h, (uint32_t)msaa, tile);
}

static void
deferred_encode(id state, id<MTLCommandBuffer> cb, uint64_t k)
{
   (void)k;
   GBDeferredState *st = state;
   if (st.tile) {
      MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
      id<MTLTexture> gs[4] = {st.g0, st.g1, st.g2, st.g3};
      for (int i = 0; i < 4; i++) {
         rp.colorAttachments[i].texture = gs[i];
         rp.colorAttachments[i].loadAction = MTLLoadActionClear;
         rp.colorAttachments[i].storeAction = MTLStoreActionDontCare;
      }
      if (st.msaa == 4u) {
         rp.colorAttachments[4].texture = st.finalMs;
         rp.colorAttachments[4].resolveTexture = st.finalTex;
         rp.colorAttachments[4].loadAction = MTLLoadActionClear;
         rp.colorAttachments[4].storeAction = MTLStoreActionMultisampleResolve;
      } else {
         rp.colorAttachments[4].texture = st.finalTex;
         rp.colorAttachments[4].loadAction = MTLLoadActionClear;
         rp.colorAttachments[4].storeAction = MTLStoreActionStore;
      }
      rp.depthAttachment.texture = st.depthTex;
      rp.depthAttachment.loadAction = MTLLoadActionClear;
      rp.depthAttachment.storeAction = MTLStoreActionDontCare;
      rp.depthAttachment.clearDepth = 1.0;

      id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
      [e setRenderPipelineState:st.pGeom];
      [e setDepthStencilState:st.dsLess];
      [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:GB_DEFERRED_QUADS * 6u];
      [e setRenderPipelineState:st.pLight];
      [e setDepthStencilState:st.dsNone];
      [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
      [e endEncoding];
   } else {
      MTLRenderPassDescriptor *rp1 = [MTLRenderPassDescriptor renderPassDescriptor];
      id<MTLTexture> gs[4] = {st.g0, st.g1, st.g2, st.g3};
      for (int i = 0; i < 4; i++) {
         rp1.colorAttachments[i].texture = gs[i];
         rp1.colorAttachments[i].loadAction = MTLLoadActionClear;
         rp1.colorAttachments[i].storeAction = MTLStoreActionStore;
      }
      rp1.depthAttachment.texture = st.depthTex;
      rp1.depthAttachment.loadAction = MTLLoadActionClear;
      rp1.depthAttachment.storeAction = MTLStoreActionDontCare;
      rp1.depthAttachment.clearDepth = 1.0;

      id<MTLRenderCommandEncoder> e1 = [cb renderCommandEncoderWithDescriptor:rp1];
      [e1 setRenderPipelineState:st.pGeom];
      [e1 setDepthStencilState:st.dsLess];
      [e1 drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:GB_DEFERRED_QUADS * 6u];
      [e1 endEncoding];

      MTLRenderPassDescriptor *rp2 = [MTLRenderPassDescriptor renderPassDescriptor];
      rp2.colorAttachments[0].texture = st.finalTex;
      rp2.colorAttachments[0].loadAction = MTLLoadActionClear;
      rp2.colorAttachments[0].storeAction = MTLStoreActionStore;
      id<MTLRenderCommandEncoder> e2 = [cb renderCommandEncoderWithDescriptor:rp2];
      [e2 setRenderPipelineState:st.pLight];
      [e2 setFragmentTexture:st.g0 atIndex:0];
      [e2 setFragmentTexture:st.g1 atIndex:1];
      [e2 setFragmentTexture:st.g2 atIndex:2];
      [e2 setFragmentTexture:st.g3 atIndex:3];
      [e2 drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
      [e2 endEncoding];
   }
}

static void
deferred_derive(const struct gb_opts *o, struct gb_result *r, const struct gb_samples *us)
{
   uint32_t w = 1920, h = 1080;
   parse_res(gb_param(o, "res", "1080p"), &w, &h);
   gb_derive_rate(r, "gpix_s", "Gpix/s", us, (double)w * h / 1e9 * 1e6);
   gb_derive_rate(r, "fps", "fps", us, 1e6);
}

static void
deferred_check(id state, struct gb_check *chk)
{
   GBDeferredState *st = state;
   uint8_t *got = malloc((size_t)st.w * st.h * 4u);
   mtl_tex_readback(st.finalTex, got, st.w, st.h, 4u);
   gb_deferred_check_fb(got, st.w, st.h, chk);
   free(got);
}

static const char *const deferred_params[] = {"mode", "res", "msaa", NULL};
static const struct mtest t_render_deferred = {
   .name = "render.deferred", .known = deferred_params, .depths = {1, 2}, .nd = 2,
   .setup = deferred_setup, .encode = deferred_encode, .derive = deferred_derive, .check = deferred_check,
};

/* ---- 6. concurrent.sram ---- */

static int
run_concurrent_sram(const struct gb_opts *o)
{
   static const char *const known[] = {"res", "msaa", NULL};
   if (!gb_check_params(o, known)) {
      gb_result_simple(o, GB_MODE_QUEUES, 1, NULL, "fail", "unknown parameter");
      return 1;
   }
   uint32_t w = 0, h = 0;
   if (!parse_res(gb_param(o, "res", "1080p"), &w, &h)) {
      gb_result_simple(o, GB_MODE_QUEUES, 1, NULL, "fail", "res must be 720p, 1080p, 1440p or 2160p");
      return 1;
   }
   long msaa = gb_param_int(o, "msaa", 4);
   if (msaa != 1 && msaa != 4) {
      gb_result_simple(o, GB_MODE_QUEUES, 1, NULL, "fail", "msaa must be 1 or 4");
      return 1;
   }
   ctx_init();
   const int depth = GB_CR_DEPTH;
   const uint64_t W = (uint64_t)o->warmup_ms * 1000000ull, R = (uint64_t)o->run_ms * 1000000ull;
   GBUberState *ub = uber_make_state(GB_UBER_SRAM);
   GBDeferredState *def = deferred_make_state(w, h, (uint32_t)msaa, true);
   GBStream *sc = [[GBStream alloc] initWithQueue:new_queue(depth) depth:depth
                                           encode:^(id<MTLCommandBuffer> cb, uint64_t k) { uber_encode(ub, cb, k); }
                                             done:nil];
   GBStream *sr = [[GBStream alloc] initWithQueue:new_queue(depth) depth:depth
                                           encode:^(id<MTLCommandBuffer> cb, uint64_t k) { deferred_encode(def, cb, k); }
                                             done:nil];
   struct gb_pass ca = {0}, ra = {0};
   stream_run(sc, false, gb_now_ns(), W, o->runs, R, &ca);
   stream_run(sr, false, gb_now_ns(), W, o->runs, R, &ra);
   uint64_t t0 = gb_now_ns() + 20000000ull;
   struct cr_thr th[2] = {{.s = (__bridge void *)sc, .t0 = t0, .warm = W, .win = R, .nwin = o->runs},
                          {.s = (__bridge void *)sr, .t0 = t0, .warm = W, .win = R, .nwin = o->runs}};
   for (int i = 0; i < 2; i++) pthread_create(&th[i].th, NULL, cr_thr_main, &th[i]);
   for (int i = 0; i < 2; i++) pthread_join(th[i].th, NULL);

   struct gb_check chk = {0};
   bool bad = ca.failed || ra.failed || th[0].pass.failed || th[1].pass.failed;
   if (!bad)
      uber_check(ub, &chk);

   struct gb_result r;
   const char *extra[3] = {"compute=uber.sram(16KB)", "render=deferred:tile", NULL};
   gb_result_begin(&r, o, GB_MODE_QUEUES, 2 * depth, extra);
   gb_result_run_info(&r, o->warmup_ms, o->runs, o->run_ms);
   struct gb_samples s[4] = {0};
   gb_pass_rate(&ca, &s[0]);
   gb_pass_rate(&ra, &s[1]);
   gb_pass_rate(&th[0].pass, &s[2]);
   gb_pass_rate(&th[1].pass, &s[3]);
   for (int i = 0; i < 4; i++) bad |= !s[i].n;
   if (bad) {
      gb_result_finish(&r, "fail", NULL, "command buffer error or no completions");
   } else {
      gb_result_metric(&r, "compute_alone_us", "us", true, &s[0], true);
      gb_result_metric(&r, "render_alone_us", "us", true, &s[1], true);
      gb_result_metric(&r, "compute_conc_us", "us", true, &s[2], true);
      gb_result_metric(&r, "render_conc_us", "us", true, &s[3], true);
      double ov = gb_median(&s[0]) / gb_median(&s[2]) + gb_median(&s[1]) / gb_median(&s[3]);
      gb_result_metric1(&r, "overlap", "x", false, ov);
      gb_result_end_metrics(&r);
      gb_result_check(&r, &chk);
      gb_result_finish(&r, chk.valid ? "ok" : "fail", "overlap",
                       chk.valid ? NULL : "compute output corrupted under SRAM contention");
   }
   for (int i = 0; i < 4; i++) gb_samples_free(&s[i]);
   gb_pass_free(&ca); gb_pass_free(&ra);
   gb_pass_free(&th[0].pass); gb_pass_free(&th[1].pass);
   return 0;
}

/* ---- 7. render.mdi (Metal ICB + bindless argument buffer) ---- */

@interface GBMdiState : NSObject
@property(nonatomic) uint32_t draws, bindless;
@property(nonatomic, strong) id<MTLTexture> target;
@property(nonatomic, strong) NSMutableArray<id<MTLTexture>> *texs;
@property(nonatomic, strong) id<MTLBuffer> vb, ib, argBuf;
@property(nonatomic, strong) id<MTLIndirectCommandBuffer> icb;
@property(nonatomic, strong) id<MTLRenderPipelineState> rp;
@property(nonatomic) const __unsafe_unretained id<MTLResource> *resPtrs;
@property(nonatomic) uint32_t *ref;
@property(nonatomic) uint32_t refCrc;
@end
@implementation GBMdiState
- (void)dealloc { free((void *)_resPtrs); free(_ref); }
@end

static id
mdi_setup(const struct gb_opts *o, char *err, size_t n)
{
   long draws = gb_param_int(o, "draws", 4096);
   long bindless = gb_param_int(o, "bindless", 1024);
   if (draws < 1 || draws > (long)GB_MDI_MAX_DRAWS) {
      snprintf(err, n, "draws must be 1..%u", GB_MDI_MAX_DRAWS);
      return nil;
   }
   if (bindless < 1 || bindless > (long)GB_MDI_MAX_BINDLESS) {
      snprintf(err, n, "bindless must be 1..%u", GB_MDI_MAX_BINDLESS);
      return nil;
   }
   GBMdiState *st = [GBMdiState new];
   st.draws = (uint32_t)draws;
   st.bindless = (uint32_t)bindless;
   st.target = tex_ex(GB_MDI_DIM, GB_MDI_DIM, MTLPixelFormatRGBA8Unorm, 1, MTLStorageModePrivate,
                      MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead);

   const float verts[8] = {0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f};
   const uint16_t idxs[6] = {0, 1, 2, 0, 2, 3};
   st.vb = buf(sizeof(verts), false);
   st.ib = buf(sizeof(idxs), false);
   mtl_buf_upload(st.vb, verts, sizeof(verts));
   mtl_buf_upload(st.ib, idxs, sizeof(idxs));

   st.texs = [NSMutableArray arrayWithCapacity:st.bindless];
   __unsafe_unretained id<MTLResource> *ptrs = (__unsafe_unretained id<MTLResource> *)calloc(st.bindless, sizeof(id<MTLResource>));
   size_t one_tex = GB_MDI_TEX_DIM * GB_MDI_TEX_DIM * sizeof(uint32_t);
   id<MTLBuffer> stg = buf(st.bindless * one_tex, true);
   id<MTLCommandQueue> q = [g_dev newCommandQueue];
   id<MTLCommandBuffer> cb = [q commandBuffer];
   id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
   for (uint32_t t = 0; t < st.bindless; t++) {
      id<MTLTexture> tx = tex_ex(GB_MDI_TEX_DIM, GB_MDI_TEX_DIM, MTLPixelFormatRGBA8Unorm, 1,
                                 MTLStorageModePrivate, MTLTextureUsageShaderRead);
      gb_mdi_fill_tex(t, (uint32_t *)((uint8_t *)stg.contents + t * one_tex));
      [bl copyFromBuffer:stg sourceOffset:t * one_tex
       sourceBytesPerRow:GB_MDI_TEX_DIM * 4 sourceBytesPerImage:one_tex
              sourceSize:MTLSizeMake(GB_MDI_TEX_DIM, GB_MDI_TEX_DIM, 1)
               toTexture:tx destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
      [st.texs addObject:tx];
      ptrs[t] = tx;
   }
   [bl endEncoding];
   [cb commit];
   [cb waitUntilCompleted];
   st.resPtrs = ptrs;

   id<MTLFunction> vf = [g_lib newFunctionWithName:@"mdi_vert"];
   id<MTLFunction> ff = [g_lib newFunctionWithName:@"mdi_frag"];
   id<MTLArgumentEncoder> ae = [ff newArgumentEncoderWithBufferIndex:0];
   st.argBuf = buf(ae.encodedLength, true);
   [ae setArgumentBuffer:st.argBuf offset:0];
   for (uint32_t t = 0; t < st.bindless; t++)
      [ae setTexture:st.texs[t] atIndex:t];

   MTLVertexDescriptor *vd = [MTLVertexDescriptor vertexDescriptor];
   vd.attributes[0].format = MTLVertexFormatFloat2;
   vd.attributes[0].offset = 0;
   vd.attributes[0].bufferIndex = 0;
   vd.layouts[0].stride = 8;

   MTLRenderPipelineDescriptor *rpd = [MTLRenderPipelineDescriptor new];
   rpd.vertexFunction = vf;
   rpd.fragmentFunction = ff;
   rpd.vertexDescriptor = vd;
   rpd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
   rpd.supportIndirectCommandBuffers = YES;
   NSError *merr = nil;
   st.rp = [g_dev newRenderPipelineStateWithDescriptor:rpd error:&merr];
   if (!st.rp)
      gb_die("mdi pipeline failed: %s", merr.localizedDescription.UTF8String);

   MTLIndirectCommandBufferDescriptor *icbd = [MTLIndirectCommandBufferDescriptor new];
   icbd.commandTypes = MTLIndirectCommandTypeDrawIndexed;
   icbd.inheritBuffers = YES;
   icbd.inheritPipelineState = YES;
   st.icb = [g_dev newIndirectCommandBufferWithDescriptor:icbd maxCommandCount:st.draws options:SHARED];
   for (uint32_t d = 0; d < st.draws; d++) {
      id<MTLIndirectRenderCommand> cmd = [st.icb indirectRenderCommandAtIndex:d];
      [cmd drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                      indexCount:6
                       indexType:MTLIndexTypeUInt16
                     indexBuffer:st.ib
               indexBufferOffset:0
                   instanceCount:1
                      baseVertex:0
                    baseInstance:d];
   }

   st.ref = malloc((size_t)GB_MDI_DIM * GB_MDI_DIM * sizeof(uint32_t));
   st.refCrc = gb_mdi_ref_fb(st.draws, st.bindless, st.ref);
   return st;
}

static void
mdi_encode(id state, id<MTLCommandBuffer> cb, uint64_t k)
{
   (void)k;
   GBMdiState *st = state;
   MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
   rp.colorAttachments[0].texture = st.target;
   rp.colorAttachments[0].loadAction = MTLLoadActionClear;
   rp.colorAttachments[0].storeAction = MTLStoreActionStore;
   rp.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 1.0);
   id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
   [e setRenderPipelineState:st.rp];
   [e setVertexBuffer:st.vb offset:0 atIndex:0];
   uint32_t bcnt = st.bindless;
   [e setVertexBytes:&bcnt length:4 atIndex:1];
   [e setFragmentBuffer:st.argBuf offset:0 atIndex:0];
   [e useResource:st.ib usage:MTLResourceUsageRead stages:MTLRenderStageVertex];
   [e useResources:st.resPtrs count:st.bindless usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
   [e executeCommandsInBuffer:st.icb withRange:NSMakeRange(0, st.draws)];
   [e endEncoding];
}

static void
mdi_derive(const struct gb_opts *o, struct gb_result *r, const struct gb_samples *us)
{
   long draws = gb_param_int(o, "draws", 4096);
   gb_derive_rate(r, "mdraws_s", "Mdraws/s", us, (double)draws);
}

static void
mdi_check(id state, struct gb_check *chk)
{
   GBMdiState *st = state;
   size_t count = (size_t)GB_MDI_DIM * GB_MDI_DIM;
   uint32_t *got = malloc(count * sizeof(uint32_t));
   mtl_tex_readback(st.target, got, GB_MDI_DIM, GB_MDI_DIM, 4u);
   gb_check_words(chk, got, st.ref, st.refCrc, count);
   free(got);
}

static const char *const mdi_params[] = {"draws", "bindless", NULL};
static const struct mtest t_render_mdi = {
   .name = "render.mdi", .known = mdi_params, .depths = {1, 4}, .nd = 2,
   .setup = mdi_setup, .encode = mdi_encode, .derive = mdi_derive, .check = mdi_check,
};

/* ---- 8. compile.pso ---- */

static int
run_compile_pso(const struct gb_opts *o)
{
   static const char *const known[] = {"kind", "count", "salt", NULL};
   if (!gb_check_params(o, known)) {
      gb_result_simple(o, GB_MODE_QUEUE, 1, NULL, "fail", "unknown parameter");
      return 1;
   }
   const char *kind = gb_param(o, "kind", "uber");
   bool is_comp = !strcmp(kind, "compute");
   bool is_uber = !strcmp(kind, "uber");
   bool is_gfx = !strcmp(kind, "graphics");
   if (!is_comp && !is_uber && !is_gfx) {
      gb_result_simple(o, GB_MODE_QUEUE, 1, NULL, "fail", "kind must be compute, graphics or uber");
      return 1;
   }
   long count = gb_param_int(o, "count", (long)GB_PSO_DEFAULT_COUNT);
   long salt = gb_param_int(o, "salt", 1);
   if (count < 1 || count > 256 || (salt != 0 && salt != 1)) {
      gb_result_simple(o, GB_MODE_QUEUE, 1, NULL, "fail", "count 1..256, salt 0|1");
      return 1;
   }
   ctx_init();
   uint32_t nonce = salt ? (uint32_t)((gb_now_ns() ^ ((uint64_t)getpid() << 16)) | 1u) : 0x51a71234u;

   NSError *err = nil;
   MTLBinaryArchiveDescriptor *ad = [MTLBinaryArchiveDescriptor new];
   id<MTLBinaryArchive> ar = [g_dev newBinaryArchiveWithDescriptor:ad error:&err];
   if (!ar)
      gb_die("MTLBinaryArchive failed: %s", err.localizedDescription.UTF8String);

   struct gb_samples cold_s = {0}, warm_s = {0};
   double cold_total = 0, warm_total = 0;
   id<MTLComputePipelineState> last_cp = nil;
   id<MTLRenderPipelineState> last_rp = nil;

   for (int phase = 0; phase < 2; phase++) {
      uint64_t t_batch0 = gb_now_ns();
      for (long i = 0; i < count; i++) {
         @autoreleasepool {
            uint32_t v0 = (uint32_t)(i + 1);
            uint32_t v1 = (uint32_t)(is_gfx ? (4u + (uint32_t)(i & 7)) : (8u + (uint32_t)(i & 15)));
            uint32_t v2 = (uint32_t)(is_uber ? 7u : 3u);
            uint32_t v3 = nonce + (uint32_t)i * 2654435761u;
            MTLFunctionConstantValues *fc = [MTLFunctionConstantValues new];
            [fc setConstantValue:&v0 type:MTLDataTypeUInt atIndex:20];
            [fc setConstantValue:&v1 type:MTLDataTypeUInt atIndex:21];
            [fc setConstantValue:&v2 type:MTLDataTypeUInt atIndex:22];
            [fc setConstantValue:&v3 type:MTLDataTypeUInt atIndex:23];

            uint64_t t0 = gb_now_ns();
            if (!is_gfx) {
               id<MTLFunction> fn = [g_lib newFunctionWithName:(is_uber ? @"pso_uber_main" : @"pso_comp_main")
                                                constantValues:fc error:&err];
               if (!fn)
                  gb_die("compile.pso compute function failed: %s", err.localizedDescription.UTF8String);
               MTLComputePipelineDescriptor *cd = [MTLComputePipelineDescriptor new];
               cd.computeFunction = fn;
               if (phase == 0) {
                  if (![ar addComputePipelineFunctionsWithDescriptor:cd error:&err])
                     gb_die("compile.pso addComputePipeline failed: %s", err.localizedDescription.UTF8String);
               } else {
                  cd.binaryArchives = @[ar];
                  last_cp = [g_dev newComputePipelineStateWithDescriptor:cd options:MTLPipelineOptionNone reflection:nil error:&err];
                  if (!last_cp)
                     gb_die("compile.pso warm compute pipeline failed: %s", err.localizedDescription.UTF8String);
               }
            } else {
               id<MTLFunction> vf = [g_lib newFunctionWithName:@"pso_gfx_vert" constantValues:fc error:&err];
               id<MTLFunction> ff = [g_lib newFunctionWithName:@"pso_gfx_frag" constantValues:fc error:&err];
               if (!vf || !ff)
                  gb_die("compile.pso graphics function failed: %s", err.localizedDescription.UTF8String);
               MTLRenderPipelineDescriptor *rd = [MTLRenderPipelineDescriptor new];
               rd.vertexFunction = vf;
               rd.fragmentFunction = ff;
               rd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
               if (phase == 0) {
                  if (![ar addRenderPipelineFunctionsWithDescriptor:rd error:&err])
                     gb_die("compile.pso addRenderPipeline failed: %s", err.localizedDescription.UTF8String);
               } else {
                  rd.binaryArchives = @[ar];
                  last_rp = [g_dev newRenderPipelineStateWithDescriptor:rd error:&err];
                  if (!last_rp)
                     gb_die("compile.pso warm render pipeline failed: %s", err.localizedDescription.UTF8String);
               }
            }
            uint64_t t1 = gb_now_ns();
            gb_samples_push(phase == 0 ? &cold_s : &warm_s, (double)(t1 - t0) / 1e6);
         }
      }
      uint64_t t_batch1 = gb_now_ns();
      if (phase == 0) cold_total = (double)(t_batch1 - t_batch0) / 1e6;
      else warm_total = (double)(t_batch1 - t_batch0) / 1e6;
   }

   /* Smoke-execute the last compiled pipeline. */
   id<MTLCommandQueue> q = [g_dev newCommandQueue];
   id<MTLCommandBuffer> cb = [q commandBuffer];
   if (!is_gfx && last_cp) {
      id<MTLBuffer> ob = buf(4096, true);
      id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
      [e setComputePipelineState:last_cp];
      [e setBuffer:ob offset:0 atIndex:0];
      [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
      [e endEncoding];
   } else if (is_gfx && last_rp) {
      id<MTLTexture> ot = tex(64, 64, MTLTextureUsageRenderTarget);
      id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:pass_desc(ot)];
      [e setRenderPipelineState:last_rp];
      [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
      [e endEncoding];
   }
   [cb commit];
   [cb waitUntilCompleted];

   struct gb_result r;
   gb_result_begin(&r, o, GB_MODE_QUEUE, 1, NULL);
   gb_result_metric(&r, "cold_per_pso_ms", "ms", true, &cold_s, true);
   gb_result_metric1(&r, "cold_total_ms", "ms", true, cold_total);
   gb_result_metric(&r, "warm_per_pso_ms", "ms", true, &warm_s, true);
   gb_result_metric1(&r, "warm_total_ms", "ms", true, warm_total);
   gb_result_metric1(&r, "cache_speedup", "x", false, warm_total > 0.0 ? cold_total / warm_total : 0.0);
   gb_result_end_metrics(&r);
   gb_json_obj_begin(&r.j, "counts");
   gb_json_int(&r.j, "pipelines", count);
   gb_json_obj_end(&r.j);
   gb_result_finish(&r, "ok", "cold_per_pso_ms", NULL);

   gb_samples_free(&cold_s);
   gb_samples_free(&warm_s);
   return 0;
}

/* ---- 9. compress.bw (mrt4 | rgba32f | msaa4 | array | storage) ---- */

enum { MCMP_MRT4, MCMP_RGBA32F, MCMP_MSAA4, MCMP_ARRAY, MCMP_STORAGE };

@interface GBCmpState : NSObject
@property(nonatomic) int kind;
@property(nonatomic) uint32_t w, h;
@property(nonatomic, strong) id<MTLTexture> g0, g1, g2, g3, msaaTex, arrTex, finalTex;
@property(nonatomic, strong) id<MTLRenderPipelineState> rpWrite, rpRead;
@property(nonatomic, strong) id<MTLComputePipelineState> cpWrite;
@end
@implementation GBCmpState
@end

static id<MTLRenderPipelineState>
cmp_rpipe(const char *fs, int n_att, const MTLPixelFormat *fmts, NSUInteger samples)
{
   MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
   d.vertexFunction = [g_lib newFunctionWithName:@"fs_vert"];
   d.fragmentFunction = [g_lib newFunctionWithName:[NSString stringWithUTF8String:fs]];
   d.rasterSampleCount = samples;
   for (int i = 0; i < n_att; i++)
      d.colorAttachments[i].pixelFormat = fmts[i];
   NSError *err = nil;
   id<MTLRenderPipelineState> p = [g_dev newRenderPipelineStateWithDescriptor:d error:&err];
   if (!p) gb_die("compress render pipeline %s: %s", fs, err.localizedDescription.UTF8String);
   return p;
}

static id
cmp_setup(const struct gb_opts *o, char *err, size_t n)
{
   const char *kind = gb_param(o, "kind", "mrt4");
   int k;
   if (!strcmp(kind, "mrt4")) k = MCMP_MRT4;
   else if (!strcmp(kind, "rgba32f")) k = MCMP_RGBA32F;
   else if (!strcmp(kind, "msaa4")) k = MCMP_MSAA4;
   else if (!strcmp(kind, "array")) k = MCMP_ARRAY;
   else if (!strcmp(kind, "storage")) k = MCMP_STORAGE;
   else { snprintf(err, n, "kind must be mrt4, rgba32f, msaa4, array or storage"); return nil; }

   uint32_t w = 0, h = 0;
   if (!parse_res(gb_param(o, "res", "1440p"), &w, &h)) {
      snprintf(err, n, "res must be 720p, 1080p, 1440p or 2160p");
      return nil;
   }
   GBCmpState *st = [GBCmpState new];
   st.kind = k;
   if (k == MCMP_ARRAY) { st.w = w >= 2560u ? 1024u : 512u; st.h = st.w; }
   else { st.w = w; st.h = h; }

   st.finalTex = tex_ex(st.w, st.h, MTLPixelFormatRGBA8Unorm, 1, MTLStorageModePrivate,
                        MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead);
   MTLPixelFormat rgba8 = MTLPixelFormatRGBA8Unorm;
   MTLPixelFormat rgba32f = MTLPixelFormatRGBA32Float;
   MTLPixelFormat mrt4[4] = {MTLPixelFormatRGBA8Unorm, MTLPixelFormatRGBA16Float,
                             MTLPixelFormatRGBA8Unorm, MTLPixelFormatR32Float};
   MTLTextureUsage rt_read = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;

   if (k == MCMP_MRT4) {
      st.g0 = tex_ex_opt(st.w, st.h, mrt4[0], 1, MTLStorageModePrivate, rt_read, true);
      st.g1 = tex_ex_opt(st.w, st.h, mrt4[1], 1, MTLStorageModePrivate, rt_read, true);
      st.g2 = tex_ex_opt(st.w, st.h, mrt4[2], 1, MTLStorageModePrivate, rt_read, true);
      st.g3 = tex_ex_opt(st.w, st.h, mrt4[3], 1, MTLStorageModePrivate, rt_read, true);
      st.rpWrite = cmp_rpipe("compress_mrt4_frag", 4, mrt4, 1);
      st.rpRead = cmp_rpipe("compress_sample4_frag", 1, &rgba8, 1);
   } else if (k == MCMP_RGBA32F) {
      st.g0 = tex_ex_opt(st.w, st.h, rgba32f, 1, MTLStorageModePrivate, rt_read, true);
      st.rpWrite = cmp_rpipe("compress_write1_frag", 1, &rgba32f, 1);
      st.rpRead = cmp_rpipe("compress_sample1_frag", 1, &rgba8, 1);
   } else if (k == MCMP_MSAA4) {
      st.msaaTex = tex_ex(st.w, st.h, rgba8, 4, MTLStorageModeMemoryless, MTLTextureUsageRenderTarget);
      st.g0 = tex_ex_opt(st.w, st.h, rgba8, 1, MTLStorageModePrivate, rt_read, true);
      st.rpWrite = cmp_rpipe("compress_write1_frag", 1, &rgba8, 4);
      st.rpRead = cmp_rpipe("compress_sample1_frag", 1, &rgba8, 1);
   } else if (k == MCMP_ARRAY) {
      MTLTextureDescriptor *ad = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:rgba8 width:st.w height:st.h mipmapped:NO];
      ad.textureType = MTLTextureType2DArray;
      ad.arrayLength = 6;
      ad.storageMode = MTLStorageModePrivate;
      ad.usage = rt_read;
      ad.hazardTrackingMode = MTLHazardTrackingModeTracked;
      st.arrTex = [g_dev newTextureWithDescriptor:ad];
      if (!st.arrTex) gb_die("compress array texture failed");
      st.rpWrite = cmp_rpipe("compress_write1_frag", 1, &rgba8, 1);
      st.rpRead = cmp_rpipe("compress_array_frag", 1, &rgba8, 1);
   } else {
      st.g0 = tex_ex_opt(st.w, st.h, rgba8, 1, MTLStorageModePrivate,
                         MTLTextureUsageShaderWrite | MTLTextureUsageShaderRead, true);
      st.cpWrite = cpipe("compress_store_main");
      st.rpRead = cmp_rpipe("compress_sample1_frag", 1, &rgba8, 1);
   }
   return st;
}

static void
cmp_encode(id state, id<MTLCommandBuffer> cb, uint64_t k)
{
   GBCmpState *st = state;
   float kf = (float)(k & 15u) * 0.03125f;
   if (st.kind == MCMP_MRT4) {
      MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
      id<MTLTexture> gs[4] = {st.g0, st.g1, st.g2, st.g3};
      for (int i = 0; i < 4; i++) {
         rp.colorAttachments[i].texture = gs[i];
         rp.colorAttachments[i].loadAction = MTLLoadActionDontCare;
         rp.colorAttachments[i].storeAction = MTLStoreActionStore;
      }
      id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
      float pc[4] = {kf, 0.25f, 0.5f, 0.0f};
      [e setRenderPipelineState:st.rpWrite];
      [e setFragmentBytes:pc length:16 atIndex:0];
      [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
      [e endEncoding];
   } else if (st.kind == MCMP_RGBA32F || st.kind == MCMP_MSAA4) {
      MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
      if (st.kind == MCMP_MSAA4) {
         rp.colorAttachments[0].texture = st.msaaTex;
         rp.colorAttachments[0].resolveTexture = st.g0;
         rp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
         rp.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
      } else {
         rp.colorAttachments[0].texture = st.g0;
         rp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
         rp.colorAttachments[0].storeAction = MTLStoreActionStore;
      }
      id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
      float pc[4] = {kf, 0.25f, 0.5f, 0.0f};
      [e setRenderPipelineState:st.rpWrite];
      [e setFragmentBytes:pc length:16 atIndex:0];
      [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
      [e endEncoding];
   } else if (st.kind == MCMP_ARRAY) {
      for (uint32_t l = 0; l < 6; l++) {
         MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
         rp.colorAttachments[0].texture = st.arrTex;
         rp.colorAttachments[0].slice = l;
         rp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
         rp.colorAttachments[0].storeAction = MTLStoreActionStore;
         id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
         float pc[4] = {kf, (float)l * 0.125f, (float)l * 0.0625f, 0.0f};
         [e setRenderPipelineState:st.rpWrite];
         [e setFragmentBytes:pc length:16 atIndex:0];
         [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
         [e endEncoding];
      }
   } else {
      struct { int32_t w, h; float k, pad; } pc = {(int32_t)st.w, (int32_t)st.h, kf, 0.0f};
      id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
      [e setComputePipelineState:st.cpWrite];
      [e setTexture:st.g0 atIndex:0];
      [e setBytes:&pc length:sizeof(pc) atIndex:0];
      [e dispatchThreadgroups:MTLSizeMake((st.w + 15u) / 16u, (st.h + 15u) / 16u, 1)
        threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
      [e endEncoding];
   }

   MTLRenderPassDescriptor *rf = [MTLRenderPassDescriptor renderPassDescriptor];
   rf.colorAttachments[0].texture = st.finalTex;
   rf.colorAttachments[0].loadAction = MTLLoadActionDontCare;
   rf.colorAttachments[0].storeAction = MTLStoreActionStore;
   id<MTLRenderCommandEncoder> ef = [cb renderCommandEncoderWithDescriptor:rf];
   [ef setRenderPipelineState:st.rpRead];
   if (st.kind == MCMP_MRT4) {
      [ef setFragmentTexture:st.g0 atIndex:0];
      [ef setFragmentTexture:st.g1 atIndex:1];
      [ef setFragmentTexture:st.g2 atIndex:2];
      [ef setFragmentTexture:st.g3 atIndex:3];
   } else if (st.kind == MCMP_ARRAY) {
      [ef setFragmentTexture:st.arrTex atIndex:0];
   } else {
      [ef setFragmentTexture:st.g0 atIndex:0];
   }
   [ef drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
   [ef endEncoding];
}

static void
cmp_derive(const struct gb_opts *o, struct gb_result *r, const struct gb_samples *us)
{
   const char *kind = gb_param(o, "kind", "mrt4");
   uint32_t w = 2560, h = 1440;
   parse_res(gb_param(o, "res", "1440p"), &w, &h);
   double b = 0;
   if (!strcmp(kind, "mrt4")) b = 44.0 * w * h;
   else if (!strcmp(kind, "rgba32f")) b = 36.0 * w * h;
   else if (!strcmp(kind, "msaa4")) b = 28.0 * w * h;
   else if (!strcmp(kind, "array")) { double d = w >= 2560u ? 1024.0 : 512.0; b = 52.0 * d * d; }
   else b = 12.0 * w * h;
   gb_derive_rate(r, "gbps", "GB/s", us, b / 1e9 * 1e6);
}

static void
cmp_check(id state, struct gb_check *chk)
{
   GBCmpState *st = state;
   size_t bytes = (size_t)st.w * st.h * 4u;
   uint8_t *got = malloc(bytes);
   mtl_tex_readback(st.finalTex, got, st.w, st.h, 4u);
   chk->done = true;
   chk->crc = gb_crc32(got, bytes);
   chk->expected = chk->crc;
   chk->valid = true;
   uint32_t nonzero = 0;
   for (uint32_t y = 0; y < st.h; y += st.h / 8u)
      for (uint32_t x = 0; x < st.w; x += st.w / 8u) {
         const uint8_t *px = got + ((size_t)y * st.w + x) * 4u;
         if (px[3] != 255u) chk->valid = false;
         if (px[0] || px[1] || px[2]) nonzero++;
      }
   if (nonzero < 32u) { chk->valid = false; chk->expected = 0u; }
   free(got);
}

static const char *const cmp_params[] = {"kind", "res", NULL};
static const struct mtest t_compress_bw = {
   .name = "compress.bw", .known = cmp_params, .depths = {1, 4}, .nd = 2,
   .setup = cmp_setup, .encode = cmp_encode, .derive = cmp_derive, .check = cmp_check,
};

/* ---- 10. overlap.passes ---- */

static void
ov_enc_comp(id<MTLComputePipelineState> cp, id<MTLBuffer> b, id<MTLComputeCommandEncoder> e)
{
   struct { uint32_t iters; float a, b; } pc = {GB_ALU_ITERS, GB_ALU_A, GB_ALU_B};
   [e setComputePipelineState:cp];
   [e setBuffer:b offset:0 atIndex:0];
   [e setBytes:&pc length:sizeof(pc) atIndex:1];
   [e dispatchThreadgroups:MTLSizeMake(GB_ALU_GROUPS / 2u, 1, 1) threadsPerThreadgroup:MTLSizeMake(GB_ALU_LOCAL, 1, 1)];
}

static void
ov_enc_render(id<MTLRenderPipelineState> rp, id<MTLTexture> t, id<MTLCommandBuffer> cb, uint64_t k,
              id<MTLFence> waitF, id<MTLFence> sigF)
{
   float color[4] = {(float)(k & 255u) / 255.0f, 0.5f, 0.25f, 0.5f};
   id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:pass_desc(t)];
   if (waitF) [e waitForFence:waitF beforeStages:MTLRenderStageVertex];
   [e setRenderPipelineState:rp];
   [e setFragmentBytes:color length:16 atIndex:0];
   [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 instanceCount:GB_FILL_LAYERS / 2u];
   if (sigF) [e updateFence:sigF afterStages:MTLRenderStageFragment];
   [e endEncoding];
}

static int
run_overlap_passes(const struct gb_opts *o)
{
   static const char *const known[] = {"kind", NULL};
   if (!gb_check_params(o, known)) {
      gb_result_simple(o, GB_MODE_QUEUE, 1, NULL, "fail", "unknown parameter");
      return 1;
   }
   const char *kind = gb_param(o, "kind", "comp_comp");
   int k = !strcmp(kind, "comp_comp") ? 0 : !strcmp(kind, "comp_render") ? 1
           : !strcmp(kind, "render_render") ? 2 : !strcmp(kind, "async_cr") ? 3 : -1;
   if (k < 0) {
      gb_result_simple(o, GB_MODE_QUEUE, 1, NULL, "fail", "kind must be comp_comp, comp_render, render_render or async_cr");
      return 1;
   }
   ctx_init();
   const uint64_t W = (uint64_t)o->warmup_ms * 1000000ull, R = (uint64_t)o->run_ms * 1000000ull;
   id<MTLComputePipelineState> cp = cpipe("alu_main");
   id<MTLRenderPipelineState> rp = rpipe("fs_vert", "color_frag", true);
   size_t cbytes = (size_t)(GB_ALU_GROUPS / 2u) * GB_ALU_LOCAL * 4u;
   id<MTLBuffer> ba = buf(cbytes, false), bb = buf(cbytes, false);
   id<MTLTexture> ia = tex(1920, 1080, MTLTextureUsageRenderTarget);
   id<MTLTexture> ib = tex(1920, 1080, MTLTextureUsageRenderTarget);
   NSMutableArray<id<MTLFence>> *fences = [NSMutableArray arrayWithCapacity:8];
   for (int i = 0; i < 8; i++)
      [fences addObject:[g_dev newFence]];

   struct gb_pass pa = {0}, pb = {0}, pnb = {0}, pbar = {0};
   if (k == 3) {
      const int depth = GB_CR_DEPTH;
      GBStream *sa = [[GBStream alloc] initWithQueue:new_queue(depth) depth:depth
                                              encode:^(id<MTLCommandBuffer> cb, uint64_t seq) {
         id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
         ov_enc_comp(cp, ba, e); [e endEncoding];
      } done:nil];
      GBStream *sb = [[GBStream alloc] initWithQueue:new_queue(depth) depth:depth
                                              encode:^(id<MTLCommandBuffer> cb, uint64_t seq) {
         ov_enc_render(rp, ib, cb, seq, nil, nil);
      } done:nil];
      GBStream *sbar = [[GBStream alloc] initWithQueue:new_queue(depth) depth:depth
                                                encode:^(id<MTLCommandBuffer> cb, uint64_t seq) {
         id<MTLFence> f = fences[seq & 7];
         id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
         ov_enc_comp(cp, ba, e); [e updateFence:f]; [e endEncoding];
         ov_enc_render(rp, ib, cb, seq, f, nil);
      } done:nil];
      stream_run(sa, false, gb_now_ns(), W, o->runs, R, &pa);
      stream_run(sb, false, gb_now_ns(), W, o->runs, R, &pb);
      uint64_t t0 = gb_now_ns() + 20000000ull;
      struct cr_thr th[2] = {{.s = (__bridge void *)sa, .t0 = t0, .warm = W, .win = R, .nwin = o->runs},
                             {.s = (__bridge void *)sb, .t0 = t0, .warm = W, .win = R, .nwin = o->runs}};
      for (int i = 0; i < 2; i++) pthread_create(&th[i].th, NULL, cr_thr_main, &th[i]);
      for (int i = 0; i < 2; i++) pthread_join(th[i].th, NULL);
      stream_run(sbar, false, gb_now_ns(), W, o->runs, R, &pbar);

      struct gb_samples ra_s = {0}, rb_s = {0}, ca_s = {0}, cb_s = {0}, bar_s = {0};
      gb_pass_rate(&pa, &ra_s); gb_pass_rate(&pb, &rb_s);
      gb_pass_rate(&th[0].pass, &ca_s); gb_pass_rate(&th[1].pass, &cb_s);
      gb_pass_rate(&pbar, &bar_s);
      bool bad = pa.failed || pb.failed || th[0].pass.failed || th[1].pass.failed || pbar.failed ||
                 !ra_s.n || !rb_s.n || !ca_s.n || !cb_s.n || !bar_s.n;
      struct gb_result r;
      gb_result_begin(&r, o, GB_MODE_QUEUES, 2 * depth, NULL);
      gb_result_run_info(&r, o->warmup_ms, o->runs, o->run_ms);
      if (bad) {
         gb_result_finish(&r, "fail", NULL, "command buffer error or no completions");
      } else {
         double ma = gb_median(&ra_s), mb = gb_median(&rb_s);
         double mca = gb_median(&ca_s), mcb = gb_median(&cb_s);
         double mnb = 1.0 / ((1.0 / mca) * (ma / (ma + mb)) + (1.0 / mcb) * (mb / (ma + mb)));
         double ov = ma / mca + mb / mcb;
         double mbar = gb_median(&bar_s);
         gb_result_metric(&r, "solo_a_us", "us", true, &ra_s, true);
         gb_result_metric(&r, "solo_b_us", "us", true, &rb_s, true);
         gb_result_metric(&r, "conc_a_us", "us", true, &ca_s, true);
         gb_result_metric(&r, "conc_b_us", "us", true, &cb_s, true);
         gb_result_metric1(&r, "nobarrier_us", "us", true, mnb);
         gb_result_metric(&r, "barrier_us", "us", true, &bar_s, true);
         gb_result_metric1(&r, "overlap_ratio", "x", false, ov);
         gb_result_metric1(&r, "barrier_penalty_us", "us", true, mbar - mnb);
         gb_result_metric1(&r, "serialization_gap", "x", false, mnb > 0.0 ? mbar / mnb : 0.0);
         gb_result_finish(&r, "ok", "overlap_ratio", NULL);
      }
      gb_samples_free(&ra_s); gb_samples_free(&rb_s); gb_samples_free(&ca_s);
      gb_samples_free(&cb_s); gb_samples_free(&bar_s);
      gb_pass_free(&pa); gb_pass_free(&pb); gb_pass_free(&th[0].pass);
      gb_pass_free(&th[1].pass); gb_pass_free(&pbar);
      return 0;
   }

   __block int phase = 0;
   GBStream *s = [[GBStream alloc] initWithQueue:new_queue(2) depth:2
                                          encode:^(id<MTLCommandBuffer> cb, uint64_t seq) {
      bool run_a = phase != 1, run_b = phase != 0, bar = phase == 3;
      if (k == 0) {
         id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:(bar ? MTLDispatchTypeSerial : MTLDispatchTypeConcurrent)];
         if (run_a) ov_enc_comp(cp, ba, e);
         if (bar) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
         if (run_b) ov_enc_comp(cp, bb, e);
         [e endEncoding];
      } else if (k == 1) {
         id<MTLFence> f = bar ? fences[seq & 7] : nil;
         if (run_a) {
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            ov_enc_comp(cp, ba, e);
            if (f) [e updateFence:f];
            [e endEncoding];
         }
         if (run_b) ov_enc_render(rp, ib, cb, seq, f, nil);
      } else {
         id<MTLFence> f = bar ? fences[seq & 7] : nil;
         if (run_a) ov_enc_render(rp, ia, cb, seq, nil, f);
         if (run_b) ov_enc_render(rp, ib, cb, seq + 1, f, nil);
      }
   } done:nil];
   phase = 0; stream_run(s, false, gb_now_ns(), W, o->runs, R, &pa);
   phase = 1; stream_run(s, false, gb_now_ns(), W, o->runs, R, &pb);
   phase = 2; stream_run(s, false, gb_now_ns(), W, o->runs, R, &pnb);
   phase = 3; stream_run(s, false, gb_now_ns(), W, o->runs, R, &pbar);

   struct gb_samples sa_s = {0}, sb_s = {0}, snb_s = {0}, sbar_s = {0};
   gb_pass_rate(&pa, &sa_s); gb_pass_rate(&pb, &sb_s);
   gb_pass_rate(&pnb, &snb_s); gb_pass_rate(&pbar, &sbar_s);
   bool bad = pa.failed || pb.failed || pnb.failed || pbar.failed || !sa_s.n || !sb_s.n || !snb_s.n || !sbar_s.n;

   struct gb_result r;
   gb_result_begin(&r, o, GB_MODE_QUEUE, 2, NULL);
   gb_result_run_info(&r, o->warmup_ms, o->runs, o->run_ms);
   if (bad) {
      gb_result_finish(&r, "fail", NULL, "command buffer error or no completions");
   } else {
      double ma = gb_median(&sa_s), mb = gb_median(&sb_s);
      double mnb = gb_median(&snb_s), mbar = gb_median(&sbar_s);
      gb_result_metric(&r, "solo_a_us", "us", true, &sa_s, true);
      gb_result_metric(&r, "solo_b_us", "us", true, &sb_s, true);
      gb_result_metric(&r, "nobarrier_us", "us", true, &snb_s, true);
      gb_result_metric(&r, "barrier_us", "us", true, &sbar_s, true);
      gb_result_metric1(&r, "overlap_ratio", "x", false, mnb > 0.0 ? (ma + mb) / mnb : 0.0);
      gb_result_metric1(&r, "barrier_penalty_us", "us", true, mbar - mnb);
      gb_result_metric1(&r, "serialization_gap", "x", false, mnb > 0.0 ? mbar / mnb : 0.0);
      gb_result_finish(&r, "ok", "overlap_ratio", NULL);
   }
   gb_samples_free(&sa_s); gb_samples_free(&sb_s); gb_samples_free(&snb_s); gb_samples_free(&sbar_s);
   gb_pass_free(&pa); gb_pass_free(&pb); gb_pass_free(&pnb); gb_pass_free(&pbar);
   return 0;
}

/* ======================= 90%-coverage Wave-2 benchmarks ======================= */

static void
mtl_set_crc_check(struct gb_check *chk, uint32_t got, uint32_t expected)
{
   chk->done = true;
   chk->crc = got;
   chk->expected = expected;
   chk->valid = (got == expected);
}

/* ---- W2.1 render.shadow ---- */

@interface GBShadowState : NSObject
@property(nonatomic) bool alphaTest;
@property(nonatomic) uint32_t res, inst;
@property(nonatomic, strong) id<MTLTexture> depthTex, recvTex;
@property(nonatomic, strong) id<MTLSamplerState> cmpSampler;
@property(nonatomic, strong) id<MTLDepthStencilState> dsLess;
@property(nonatomic, strong) id<MTLRenderPipelineState> pDepth, pRecv;
@end
@implementation GBShadowState @end

static id
shadow_setup(const struct gb_opts *o, char *err, size_t n)
{
   const char *mode = gb_param(o, "mode", "depth_only");
   bool alpha = !strcmp(mode, "alpha_test");
   if (!alpha && strcmp(mode, "depth_only")) {
      snprintf(err, n, "mode must be depth_only or alpha_test");
      return nil;
   }
   const char *fmt_s = gb_param(o, "fmt", "d32f");
   MTLPixelFormat dfmt;
   if (!strcmp(fmt_s, "d32f")) dfmt = MTLPixelFormatDepth32Float;
   else if (!strcmp(fmt_s, "d16")) dfmt = MTLPixelFormatDepth16Unorm;
   else {
      snprintf(err, n, "fmt must be d32f or d16");
      return nil;
   }
   long res = gb_param_int(o, "res", 2048);
   long inst = gb_param_int(o, "inst", GB_SHADOW_DEFAULT_INST);
   if (res < 256 || res > 4096 || inst < 1024 || inst > 16384) {
      snprintf(err, n, "res 256..4096, inst 1024..16384");
      return nil;
   }

   GBShadowState *st = [GBShadowState new];
   st.alphaTest = alpha;
   st.res = (uint32_t)res;
   st.inst = (uint32_t)inst;

   MTLTextureDescriptor *dd = [MTLTextureDescriptor new];
   dd.textureType = MTLTextureType2DArray;
   dd.pixelFormat = dfmt;
   dd.width = st.res;
   dd.height = st.res;
   dd.arrayLength = GB_SHADOW_CASCADES;
   dd.storageMode = MTLStorageModePrivate;
   dd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
   dd.hazardTrackingMode = MTLHazardTrackingModeTracked;
   st.depthTex = [g_dev newTextureWithDescriptor:dd];
   if (!st.depthTex) gb_die("shadow depth array failed");

   st.recvTex = tex_ex_opt(GB_SHADOW_RECV_DIM, GB_SHADOW_RECV_DIM, MTLPixelFormatRGBA8Unorm, 1,
                           MTLStorageModePrivate, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead, true);

   MTLSamplerDescriptor *sd = [MTLSamplerDescriptor new];
   sd.minFilter = MTLSamplerMinMagFilterLinear;
   sd.magFilter = MTLSamplerMinMagFilterLinear;
   sd.sAddressMode = MTLSamplerAddressModeClampToEdge;
   sd.tAddressMode = MTLSamplerAddressModeClampToEdge;
   sd.compareFunction = MTLCompareFunctionLess;
   st.cmpSampler = [g_dev newSamplerStateWithDescriptor:sd];

   MTLDepthStencilDescriptor *dsd = [MTLDepthStencilDescriptor new];
   dsd.depthCompareFunction = MTLCompareFunctionLess;
   dsd.depthWriteEnabled = YES;
   st.dsLess = [g_dev newDepthStencilStateWithDescriptor:dsd];

   NSError *merr = nil;
   MTLRenderPipelineDescriptor *dp = [MTLRenderPipelineDescriptor new];
   dp.vertexFunction = [g_lib newFunctionWithName:@"shadow_depth_vert"];
   dp.fragmentFunction = alpha ? [g_lib newFunctionWithName:@"shadow_alpha_frag"] : nil;
   dp.depthAttachmentPixelFormat = dfmt;
   st.pDepth = [g_dev newRenderPipelineStateWithDescriptor:dp error:&merr];
   if (!st.pDepth) gb_die("shadow depth pipe failed: %s", merr.localizedDescription.UTF8String);

   MTLRenderPipelineDescriptor *rp = [MTLRenderPipelineDescriptor new];
   rp.vertexFunction = [g_lib newFunctionWithName:@"fs_vert"];
   rp.fragmentFunction = [g_lib newFunctionWithName:@"shadow_pcf_frag"];
   rp.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
   st.pRecv = [g_dev newRenderPipelineStateWithDescriptor:rp error:&merr];
   if (!st.pRecv) gb_die("shadow recv pipe failed: %s", merr.localizedDescription.UTF8String);
   return st;
}

static void
shadow_encode(id state, id<MTLCommandBuffer> cb, uint64_t k)
{
   (void)k;
   GBShadowState *st = state;
   for (uint32_t c = 0; c < GB_SHADOW_CASCADES; c++) {
      MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
      rp.depthAttachment.texture = st.depthTex;
      rp.depthAttachment.slice = c;
      rp.depthAttachment.loadAction = MTLLoadActionClear;
      rp.depthAttachment.storeAction = MTLStoreActionStore;
      rp.depthAttachment.clearDepth = 1.0;
      id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
      [e setRenderPipelineState:st.pDepth];
      [e setDepthStencilState:st.dsLess];
      uint32_t pc[2] = {c, st.res};
      [e setVertexBytes:pc length:sizeof(pc) atIndex:0];
      [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6 instanceCount:st.inst];
      [e endEncoding];
   }
   MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
   rp.colorAttachments[0].texture = st.recvTex;
   rp.colorAttachments[0].loadAction = MTLLoadActionClear;
   rp.colorAttachments[0].storeAction = MTLStoreActionStore;
   rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
   id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
   [e setRenderPipelineState:st.pRecv];
   [e setFragmentTexture:st.depthTex atIndex:0];
   [e setFragmentSamplerState:st.cmpSampler atIndex:0];
   float inv_res = 1.0f / (float)st.res;
   [e setFragmentBytes:&inv_res length:sizeof(inv_res) atIndex:0];
   [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
   [e endEncoding];
}

static void
shadow_derive(const struct gb_opts *o, struct gb_result *r, const struct gb_samples *us)
{
   long inst = gb_param_int(o, "inst", GB_SHADOW_DEFAULT_INST);
   long res = gb_param_int(o, "res", 2048);
   double tris = (double)GB_SHADOW_CASCADES * (double)inst * 2.0;
   double pix = (double)GB_SHADOW_CASCADES * (double)res * (double)res +
                (double)GB_SHADOW_RECV_DIM * (double)GB_SHADOW_RECV_DIM;
   gb_derive_rate(r, "mtri_s", "Mtri/s", us, tris);
   gb_derive_rate(r, "gpix_s", "Gpix/s", us, pix / 1e3);
}

static void
shadow_check(id state, struct gb_check *chk)
{
   GBShadowState *st = state;
   uint8_t *got = malloc((size_t)GB_SHADOW_RECV_DIM * GB_SHADOW_RECV_DIM * 4u);
   mtl_tex_readback(st.recvTex, got, GB_SHADOW_RECV_DIM, GB_SHADOW_RECV_DIM, 4u);
   gb_shadow_check_fb(got, GB_SHADOW_RECV_DIM, GB_SHADOW_RECV_DIM, st.alphaTest, chk);
   free(got);
}

static const char *const shadow_params[] = {"mode", "fmt", "res", "inst", NULL};
static const struct mtest t_render_shadow = {
   .name = "render.shadow", .known = shadow_params, .depths = {1, 2}, .nd = 2,
   .setup = shadow_setup, .encode = shadow_encode, .derive = shadow_derive, .check = shadow_check,
};

/* ---- W2.2 compute.cull_mdi ---- */

@interface GBCullMdiState : NSObject
@property(nonatomic) uint32_t objs, visiblePct, expectedVis, expectedCrc;
@property(nonatomic, strong) id<MTLComputePipelineState> pCull;
@property(nonatomic, strong) id<MTLRenderPipelineState> pDraw;
@property(nonatomic, strong) id<MTLBuffer> objsBuf, icbArgBuf, rangeBuf, ibBuf;
@property(nonatomic, strong) id<MTLIndirectCommandBuffer> icb;
@property(nonatomic, strong) id<MTLTexture> fbTex;
@end
@implementation GBCullMdiState @end

static id
cull_mdi_setup(const struct gb_opts *o, char *err, size_t n)
{
   long objs = gb_param_int(o, "objs", GB_CULL_MAX_OBJS);
   long vis = gb_param_int(o, "visible", 25);
   if (objs < 64 || objs > (long)GB_CULL_MAX_OBJS || vis < 0 || vis > 100) {
      snprintf(err, n, "objs 64..16384, visible 0..100");
      return nil;
   }
   GBCullMdiState *st = [GBCullMdiState new];
   st.objs = (uint32_t)objs;
   st.visiblePct = (uint32_t)vis;

   struct gb_cull_obj *host = calloc(st.objs, sizeof(*host));
   st.expectedVis = gb_cull_mdi_fill_objects(st.objs, st.visiblePct, host);
   uint32_t *ref = malloc((size_t)GB_CULL_DIM * GB_CULL_DIM * 4u);
   st.expectedCrc = gb_cull_mdi_ref_fb(host, st.objs, ref);
   free(ref);

   st.objsBuf = buf_tracked((size_t)st.objs * sizeof(struct gb_cull_obj), false);
   mtl_buf_upload(st.objsBuf, host, (size_t)st.objs * sizeof(struct gb_cull_obj));
   free(host);

   static const uint16_t idx[6] = {0, 1, 2, 0, 2, 3};
   st.ibBuf = buf_tracked(sizeof(idx), false);
   mtl_buf_upload(st.ibBuf, idx, sizeof(idx));
   st.rangeBuf = buf_tracked(16, false);

   MTLIndirectCommandBufferDescriptor *idsc = [MTLIndirectCommandBufferDescriptor new];
   idsc.commandTypes = MTLIndirectCommandTypeDrawIndexed;
   idsc.inheritBuffers = YES;
   idsc.inheritPipelineState = YES;
   st.icb = [g_dev newIndirectCommandBufferWithDescriptor:idsc
                                          maxCommandCount:st.objs
                                                  options:MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeTracked];
   if (!st.icb) gb_die("cull_mdi ICB allocation failed");

   id<MTLFunction> cf = [g_lib newFunctionWithName:@"cull_mdi_comp"];
   if (!cf) gb_die("missing cull_mdi_comp");
   NSError *merr = nil;
   st.pCull = [g_dev newComputePipelineStateWithFunction:cf error:&merr];
   if (!st.pCull) gb_die("cull_mdi compute pipe failed: %s", merr.localizedDescription.UTF8String);

   id<MTLArgumentEncoder> ae = [cf newArgumentEncoderWithBufferIndex:1];
   st.icbArgBuf = buf_tracked(ae.encodedLength, true);
   [ae setArgumentBuffer:st.icbArgBuf offset:0];
   [ae setIndirectCommandBuffer:st.icb atIndex:0];

   MTLRenderPipelineDescriptor *rp = [MTLRenderPipelineDescriptor new];
   rp.vertexFunction = [g_lib newFunctionWithName:@"cull_mdi_vert"];
   rp.fragmentFunction = [g_lib newFunctionWithName:@"cull_mdi_frag"];
   rp.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
   rp.supportIndirectCommandBuffers = YES;
   st.pDraw = [g_dev newRenderPipelineStateWithDescriptor:rp error:&merr];
   if (!st.pDraw) gb_die("cull_mdi render pipe failed: %s", merr.localizedDescription.UTF8String);

   st.fbTex = tex_ex_opt(GB_CULL_DIM, GB_CULL_DIM, MTLPixelFormatRGBA8Unorm, 1,
                         MTLStorageModePrivate, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead, true);
   return st;
}

static void
cull_mdi_encode(id state, id<MTLCommandBuffer> cb, uint64_t k)
{
   (void)k;
   GBCullMdiState *st = state;
   id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
   [b fillBuffer:st.rangeBuf range:NSMakeRange(0, 8) value:0];
   [b resetCommandsInBuffer:st.icb withRange:NSMakeRange(0, st.objs)];
   [b endEncoding];

   id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
   [ce setComputePipelineState:st.pCull];
   [ce useResource:st.icb usage:MTLResourceUsageWrite];
   [ce setBuffer:st.objsBuf offset:0 atIndex:0];
   [ce setBuffer:st.icbArgBuf offset:0 atIndex:1];
   [ce setBuffer:st.rangeBuf offset:0 atIndex:2];
   [ce setBuffer:st.ibBuf offset:0 atIndex:3];
   uint32_t n_objs = st.objs;
   [ce setBytes:&n_objs length:4 atIndex:4];
   [ce dispatchThreadgroups:MTLSizeMake((st.objs + GB_CULL_LOCAL - 1u) / GB_CULL_LOCAL, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(GB_CULL_LOCAL, 1, 1)];
   [ce endEncoding];

   MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
   rp.colorAttachments[0].texture = st.fbTex;
   rp.colorAttachments[0].loadAction = MTLLoadActionClear;
   rp.colorAttachments[0].storeAction = MTLStoreActionStore;
   rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
   id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
   [re setRenderPipelineState:st.pDraw];
   [re setVertexBuffer:st.objsBuf offset:0 atIndex:0];
   [re useResource:st.icb usage:MTLResourceUsageRead stages:MTLRenderStageVertex];
   [re useResource:st.ibBuf usage:MTLResourceUsageRead stages:MTLRenderStageVertex];
   [re executeCommandsInBuffer:st.icb indirectBuffer:st.rangeBuf indirectBufferOffset:0];
   [re endEncoding];
}

static void
cull_mdi_derive(const struct gb_opts *o, struct gb_result *r, const struct gb_samples *us)
{
   long objs = gb_param_int(o, "objs", GB_CULL_MAX_OBJS);
   long vis = gb_param_int(o, "visible", 25);
   gb_derive_rate(r, "mobjs_s", "Mobjs/s", us, (double)objs);
   gb_derive_rate(r, "mdraws_s", "Mdraws/s", us, (double)objs * (double)vis / 100.0);
}

static void
cull_mdi_check(id state, struct gb_check *chk)
{
   GBCullMdiState *st = state;
   uint32_t rng[2] = {0, 0};
   mtl_buf_readback(st.rangeBuf, rng, sizeof(rng));
   uint8_t *fb = malloc((size_t)GB_CULL_DIM * GB_CULL_DIM * 4u);
   mtl_tex_readback(st.fbTex, fb, GB_CULL_DIM, GB_CULL_DIM, 4u);
   uint32_t got = gb_crc32(fb, (size_t)GB_CULL_DIM * GB_CULL_DIM * 4u);
   free(fb);
   mtl_set_crc_check(chk, got, st.expectedCrc);
   if (rng[1] != st.expectedVis) {
      chk->valid = false;
      gb_log("compute.cull_mdi visible count mismatch: got=%u expected=%u", rng[1], st.expectedVis);
   }
}

static const char *const cull_mdi_params[] = {"objs", "visible", NULL};
static const struct mtest t_compute_cull_mdi = {
   .name = "compute.cull_mdi", .known = cull_mdi_params, .depths = {1, 2}, .nd = 2,
   .setup = cull_mdi_setup, .encode = cull_mdi_encode, .derive = cull_mdi_derive, .check = cull_mdi_check,
};

/* ---- W2.3 render.bindless_ubo ---- */

@interface GBBuboState : NSObject
@property(nonatomic) uint32_t draws, expectedCrc;
@property(nonatomic, strong) id<MTLRenderPipelineState> pipe;
@property(nonatomic, strong) NSArray<id<MTLBuffer>> *banks;
@property(nonatomic, strong) id<MTLBuffer> argBuf;
@property(nonatomic, strong) id<MTLHeap> aliasHeap;
@property(nonatomic, strong) id<MTLTexture> rtAlias, rtFinal;
@end
@implementation GBBuboState @end

static id
bubo_setup(const struct gb_opts *o, char *err, size_t n)
{
   const char *mode = gb_param(o, "mode", "ubo_vec4");
   if (strcmp(mode, "ubo_vec4") && strcmp(mode, "desc_buf")) {
      snprintf(err, n, "mode must be ubo_vec4 or desc_buf");
      return nil;
   }
   long draws = gb_param_int(o, "draws", GB_BUBO_MAX_DRAWS);
   if (draws < 1 || draws > (long)GB_BUBO_MAX_DRAWS) {
      snprintf(err, n, "draws must be 1..2048");
      return nil;
   }
   GBBuboState *st = [GBBuboState new];
   st.draws = (uint32_t)draws;
   uint32_t *ref = malloc((size_t)GB_BUBO_DIM * GB_BUBO_DIM * 4u);
   st.expectedCrc = gb_bubo_ref_fb(st.draws, ref);
   free(ref);

   NSMutableArray<id<MTLBuffer>> *banks = [NSMutableArray arrayWithCapacity:GB_BUBO_BANKS];
   float *tmp = malloc(GB_BUBO_ENTRIES * 4u * sizeof(float));
   for (uint32_t b = 0; b < GB_BUBO_BANKS; b++) {
      gb_bubo_fill_bank(b, tmp);
      id<MTLBuffer> ub = buf_tracked(GB_BUBO_ENTRIES * 16u, false);
      mtl_buf_upload(ub, tmp, GB_BUBO_ENTRIES * 16u);
      [banks addObject:ub];
   }
   free(tmp);
   st.banks = banks;

   id<MTLFunction> ff = [g_lib newFunctionWithName:@"bubo_frag"];
   id<MTLArgumentEncoder> ae = [ff newArgumentEncoderWithBufferIndex:0];
   st.argBuf = buf_tracked(ae.encodedLength, true);
   [ae setArgumentBuffer:st.argBuf offset:0];
   for (uint32_t b = 0; b < GB_BUBO_BANKS; b++)
      [ae setBuffer:banks[b] offset:0 atIndex:b];

   MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                 width:GB_BUBO_DIM
                                                                                height:GB_BUBO_DIM
                                                                             mipmapped:NO];
   td.storageMode = MTLStorageModePrivate;
   td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
   td.hazardTrackingMode = MTLHazardTrackingModeTracked;
   MTLSizeAndAlign sa = [g_dev heapTextureSizeAndAlignWithDescriptor:td];
   MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
   hd.type = MTLHeapTypePlacement;
   hd.size = sa.size + sa.align;
   hd.storageMode = MTLStorageModePrivate;
   hd.hazardTrackingMode = MTLHazardTrackingModeTracked;
   st.aliasHeap = [g_dev newHeapWithDescriptor:hd];
   if (!st.aliasHeap) gb_die("bubo alias heap failed");
   st.rtAlias = [st.aliasHeap newTextureWithDescriptor:td offset:0];
   st.rtFinal = [st.aliasHeap newTextureWithDescriptor:td offset:0];
   if (!st.rtAlias || !st.rtFinal) gb_die("bubo aliased textures failed");

   MTLRenderPipelineDescriptor *rp = [MTLRenderPipelineDescriptor new];
   rp.vertexFunction = [g_lib newFunctionWithName:@"bubo_vert"];
   rp.fragmentFunction = ff;
   rp.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
   NSError *merr = nil;
   st.pipe = [g_dev newRenderPipelineStateWithDescriptor:rp error:&merr];
   if (!st.pipe) gb_die("bubo pipe failed: %s", merr.localizedDescription.UTF8String);
   return st;
}

static void
bubo_encode(id state, id<MTLCommandBuffer> cb, uint64_t k)
{
   (void)k;
   GBBuboState *st = state;
   __unsafe_unretained id<MTLResource> res[GB_BUBO_BANKS];
   for (uint32_t b = 0; b < GB_BUBO_BANKS; b++)
      res[b] = st.banks[b];

   MTLRenderPassDescriptor *rp1 = [MTLRenderPassDescriptor renderPassDescriptor];
   rp1.colorAttachments[0].texture = st.rtAlias;
   rp1.colorAttachments[0].loadAction = MTLLoadActionClear;
   rp1.colorAttachments[0].storeAction = MTLStoreActionStore;
   rp1.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
   id<MTLRenderCommandEncoder> e1 = [cb renderCommandEncoderWithDescriptor:rp1];
   [e1 setRenderPipelineState:st.pipe];
   [e1 setFragmentBuffer:st.argBuf offset:0 atIndex:0];
   [e1 useResources:res count:GB_BUBO_BANKS usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
   uint32_t wdraws = st.draws > 64u ? 64u : st.draws;
   for (uint32_t d = 0; d < wdraws; d++) {
      [e1 setVertexBytes:&d length:4 atIndex:0];
      [e1 drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
   }
   [e1 endEncoding];

   MTLRenderPassDescriptor *rp2 = [MTLRenderPassDescriptor renderPassDescriptor];
   rp2.colorAttachments[0].texture = st.rtFinal;
   rp2.colorAttachments[0].loadAction = MTLLoadActionClear;
   rp2.colorAttachments[0].storeAction = MTLStoreActionStore;
   rp2.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
   id<MTLRenderCommandEncoder> e2 = [cb renderCommandEncoderWithDescriptor:rp2];
   [e2 setRenderPipelineState:st.pipe];
   [e2 setFragmentBuffer:st.argBuf offset:0 atIndex:0];
   [e2 useResources:res count:GB_BUBO_BANKS usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
   for (uint32_t d = 0; d < st.draws; d++) {
      [e2 setVertexBytes:&d length:4 atIndex:0];
      [e2 drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
   }
   [e2 endEncoding];
}

static void
bubo_derive(const struct gb_opts *o, struct gb_result *r, const struct gb_samples *us)
{
   long draws = gb_param_int(o, "draws", GB_BUBO_MAX_DRAWS);
   gb_derive_rate(r, "kdraws_s", "kdraws/s", us, (double)draws * 1e3);
}

static void
bubo_check(id state, struct gb_check *chk)
{
   GBBuboState *st = state;
   uint8_t *fb = malloc((size_t)GB_BUBO_DIM * GB_BUBO_DIM * 4u);
   mtl_tex_readback(st.rtFinal, fb, GB_BUBO_DIM, GB_BUBO_DIM, 4u);
   uint32_t got = gb_crc32(fb, (size_t)GB_BUBO_DIM * GB_BUBO_DIM * 4u);
   free(fb);
   mtl_set_crc_check(chk, got, st.expectedCrc);
}

static const char *const bubo_params[] = {"mode", "draws", NULL};
static const struct mtest t_render_bindless_ubo = {
   .name = "render.bindless_ubo", .known = bubo_params, .depths = {1, 2}, .nd = 2,
   .setup = bubo_setup, .encode = bubo_encode, .derive = bubo_derive, .check = bubo_check,
};

/* ---- W2.4 compute.fp16 ---- */

@interface GBFp16State : NSObject
@property(nonatomic) bool gemv;
@property(nonatomic) uint32_t expectedCrc;
@property(nonatomic, strong) id<MTLComputePipelineState> cp;
@property(nonatomic, strong) id<MTLBuffer> wBuf, xBuf, outBuf;
@end
@implementation GBFp16State @end

static id
fp16_setup(const struct gb_opts *o, char *err, size_t n)
{
   const char *mode = gb_param(o, "mode", "gemv");
   bool gemv = !strcmp(mode, "gemv");
   if (!gemv && strcmp(mode, "alu_mix")) {
      snprintf(err, n, "mode must be gemv or alu_mix");
      return nil;
   }
   GBFp16State *st = [GBFp16State new];
   st.gemv = gemv;
   if (gemv) {
      size_t wb = (size_t)GB_FP16_GEMV_M * GB_FP16_GEMV_K;
      size_t xb = (size_t)GB_FP16_GEMV_K * 2u;
      size_t yb = (size_t)GB_FP16_GEMV_M * sizeof(float);
      uint32_t *wh = malloc(wb), *xh = malloc(xb);
      float *yref = malloc(yb);
      gb_fp16_gemv_fill(wh, xh);
      st.expectedCrc = gb_fp16_gemv_ref(wh, xh, yref);
      free(yref);
      st.wBuf = buf(wb, false);
      st.xBuf = buf(xb, false);
      st.outBuf = buf(yb, false);
      mtl_buf_upload(st.wBuf, wh, wb);
      mtl_buf_upload(st.xBuf, xh, xb);
      free(wh); free(xh);
      st.cp = cpipe("fp16_gemv_main");
   } else {
      uint32_t nthr = GB_FP16_ALUMIX_GROUPS * GB_FP16_ALUMIX_LOCAL;
      float *ref = malloc((size_t)nthr * sizeof(float));
      st.expectedCrc = gb_fp16_alumix_ref(nthr, GB_FP16_ALUMIX_ITERS, -1.0f, 0.25f, ref);
      free(ref);
      st.outBuf = buf((size_t)nthr * sizeof(float), false);
      st.cp = cpipe("fp16_alumix_main");
   }
   return st;
}

static void
fp16_encode(id state, id<MTLCommandBuffer> cb, uint64_t k)
{
   (void)k;
   GBFp16State *st = state;
   id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
   [e setComputePipelineState:st.cp];
   if (st.gemv) {
      [e setBuffer:st.wBuf offset:0 atIndex:0];
      [e setBuffer:st.xBuf offset:0 atIndex:1];
      [e setBuffer:st.outBuf offset:0 atIndex:2];
      [e dispatchThreadgroups:MTLSizeMake(GB_FP16_GEMV_M / 4u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(GB_FP16_GEMV_LOCAL, 1, 1)];
   } else {
      struct { uint32_t iters; float a, b; } pc = {GB_FP16_ALUMIX_ITERS, -1.0f, 0.25f};
      [e setBuffer:st.outBuf offset:0 atIndex:0];
      [e setBytes:&pc length:sizeof(pc) atIndex:1];
      [e dispatchThreadgroups:MTLSizeMake(GB_FP16_ALUMIX_GROUPS, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(GB_FP16_ALUMIX_LOCAL, 1, 1)];
   }
   [e endEncoding];
}

static void
fp16_derive(const struct gb_opts *o, struct gb_result *r, const struct gb_samples *us)
{
   if (!strcmp(gb_param(o, "mode", "gemv"), "gemv")) {
      double bytes = (double)GB_FP16_GEMV_M * GB_FP16_GEMV_K + (double)GB_FP16_GEMV_K * 2.0 +
                     (double)GB_FP16_GEMV_M * 4.0;
      double flops = 2.0 * (double)GB_FP16_GEMV_M * (double)GB_FP16_GEMV_K;
      gb_derive_rate(r, "gbps", "GB/s", us, bytes / 1e3);
      gb_derive_rate(r, "gflops", "GFLOP/s", us, flops / 1e3);
   } else {
      gb_derive_rate(r, "gflops", "GFLOP/s", us, GB_FP16_ALUMIX_FLOP / 1e3);
   }
}

static void
fp16_check(id state, struct gb_check *chk)
{
   GBFp16State *st = state;
   size_t bytes = st.gemv ? (size_t)GB_FP16_GEMV_M * sizeof(float)
                          : (size_t)GB_FP16_ALUMIX_GROUPS * GB_FP16_ALUMIX_LOCAL * sizeof(float);
   void *got = malloc(bytes);
   mtl_buf_readback(st.outBuf, got, bytes);
   mtl_set_crc_check(chk, gb_crc32(got, bytes), st.expectedCrc);
   free(got);
}

static const char *const fp16_params[] = {"mode", NULL};
static const struct mtest t_compute_fp16 = {
   .name = "compute.fp16", .known = fp16_params, .depths = {1, 4}, .nd = 2,
   .setup = fp16_setup, .encode = fp16_encode, .derive = fp16_derive, .check = fp16_check,
};

/* ---- W2.5 transfer.ops ---- */

@interface GBXferState : NSObject
@property(nonatomic) int kind;
@property(nonatomic) uint32_t w, h, mips, expectedCrc;
@property(nonatomic, strong) id<MTLBuffer> staging;
@property(nonatomic, strong) id<MTLTexture> tex;
@end
@implementation GBXferState @end

static id
xfer_setup(const struct gb_opts *o, char *err, size_t n)
{
   const char *k = gb_param(o, "kind", "clear_4m");
   GBXferState *st = [GBXferState new];
   if (!strcmp(k, "clear_4m")) {
      st.kind = 0; st.w = GB_XFER_4M_DIM; st.h = GB_XFER_4M_DIM; st.mips = 1;
      st.expectedCrc = gb_transfer_clear_ref_crc(st.w, st.h);
   } else if (!strcmp(k, "clear_16m")) {
      st.kind = 1; st.w = GB_XFER_16M_DIM; st.h = GB_XFER_16M_DIM; st.mips = 1;
      st.expectedCrc = gb_transfer_clear_ref_crc(st.w, st.h);
   } else if (!strcmp(k, "copy_b2i")) {
      st.kind = 2; st.w = GB_XFER_16M_DIM; st.h = GB_XFER_16M_DIM; st.mips = 1;
      size_t bytes = (size_t)st.w * st.h * 4u;
      st.staging = buf_tracked(bytes, true);
      gb_transfer_fill_rgba(st.w, st.h, st.staging.contents);
      st.expectedCrc = gb_crc32(st.staging.contents, bytes);
   } else if (!strcmp(k, "mipchain")) {
      st.kind = 3; st.w = GB_XFER_MIP_W; st.h = GB_XFER_MIP_H; st.mips = GB_XFER_MIP_LEVELS;
   } else {
      snprintf(err, n, "kind must be clear_4m, clear_16m, copy_b2i or mipchain");
      return nil;
   }
   MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                 width:st.w
                                                                                height:st.h
                                                                             mipmapped:(st.mips > 1)];
   td.mipmapLevelCount = st.mips;
   td.storageMode = MTLStorageModePrivate;
   td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
   td.hazardTrackingMode = MTLHazardTrackingModeTracked;
   st.tex = [g_dev newTextureWithDescriptor:td];
   if (!st.tex) gb_die("transfer.ops texture failed");
   if (st.kind == 3) {
      size_t bytes = (size_t)st.w * st.h * 4u;
      id<MTLBuffer> up = buf_tracked(bytes, true);
      gb_transfer_fill_mip0(st.w, st.h, up.contents);
      id<MTLCommandQueue> q = new_queue(2);
      id<MTLCommandBuffer> cb = [q commandBuffer];
      id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
      [b copyFromBuffer:up sourceOffset:0 sourceBytesPerRow:(size_t)st.w * 4u
       sourceBytesPerImage:bytes sourceSize:MTLSizeMake(st.w, st.h, 1)
                 toTexture:st.tex destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
      [b endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
   }
   return st;
}

static void
xfer_encode(id state, id<MTLCommandBuffer> cb, uint64_t k)
{
   (void)k;
   GBXferState *st = state;
   if (st.kind <= 1) {
      MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
      rp.colorAttachments[0].texture = st.tex;
      rp.colorAttachments[0].loadAction = MTLLoadActionClear;
      rp.colorAttachments[0].storeAction = MTLStoreActionStore;
      rp.colorAttachments[0].clearColor = MTLClearColorMake(192.0 / 255.0, 128.0 / 255.0, 64.0 / 255.0, 1.0);
      id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
      [e endEncoding];
   } else if (st.kind == 2) {
      id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
      size_t row = (size_t)st.w * 4u;
      [b copyFromBuffer:st.staging sourceOffset:0 sourceBytesPerRow:row
       sourceBytesPerImage:row * st.h sourceSize:MTLSizeMake(st.w, st.h, 1)
                 toTexture:st.tex destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
      [b endEncoding];
   } else {
      id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
      [b generateMipmapsForTexture:st.tex];
      [b endEncoding];
   }
}

static void
xfer_derive(const struct gb_opts *o, struct gb_result *r, const struct gb_samples *us)
{
   const char *k = gb_param(o, "kind", "clear_4m");
   double bytes = 0.0;
   if (!strcmp(k, "clear_4m")) bytes = (double)GB_XFER_4M_DIM * GB_XFER_4M_DIM * 4.0;
   else if (!strcmp(k, "clear_16m") || !strcmp(k, "copy_b2i"))
      bytes = (double)GB_XFER_16M_DIM * GB_XFER_16M_DIM * 4.0;
   else {
      uint32_t mw = GB_XFER_MIP_W, mh = GB_XFER_MIP_H;
      for (uint32_t i = 1; i < GB_XFER_MIP_LEVELS; i++) {
         uint32_t nw = mw > 1 ? mw / 2 : 1, nh = mh > 1 ? mh / 2 : 1;
         bytes += ((double)mw * mh + (double)nw * nh) * 4.0;
         mw = nw; mh = nh;
      }
   }
   gb_derive_rate(r, "gbps", "GB/s", us, bytes / 1e3);
}

static void
xfer_check(id state, struct gb_check *chk)
{
   GBXferState *st = state;
   if (st.kind != 3) {
      size_t bytes = (size_t)st.w * st.h * 4u;
      uint8_t *got = malloc(bytes);
      mtl_tex_readback(st.tex, got, st.w, st.h, 4u);
      mtl_set_crc_check(chk, gb_crc32(got, bytes), st.expectedCrc);
      free(got);
   } else {
      uint32_t m4w = st.w >> 4, m4h = st.h >> 4;
      size_t b4_bytes = (size_t)m4w * m4h * 4u;
      id<MTLBuffer> b4 = buf_tracked(b4_bytes, true);
      id<MTLBuffer> bl = buf_tracked(16, true);
      id<MTLCommandQueue> q = new_queue(2);
      id<MTLCommandBuffer> cb = [q commandBuffer];
      id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
      [b copyFromTexture:st.tex sourceSlice:0 sourceLevel:4 sourceOrigin:MTLOriginMake(0, 0, 0)
              sourceSize:MTLSizeMake(m4w, m4h, 1) toBuffer:b4 destinationOffset:0
       destinationBytesPerRow:(size_t)m4w * 4u destinationBytesPerImage:b4_bytes];
      [b copyFromTexture:st.tex sourceSlice:0 sourceLevel:(st.mips - 1u) sourceOrigin:MTLOriginMake(0, 0, 0)
              sourceSize:MTLSizeMake(1, 1, 1) toBuffer:bl destinationOffset:0
       destinationBytesPerRow:4 destinationBytesPerImage:4];
      [b endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      gb_transfer_check_mipchain(b4.contents, m4w, m4h, bl.contents, chk);
   }
}

static const char *const xfer_params[] = {"kind", NULL};
static const struct mtest t_transfer_ops = {
   .name = "transfer.ops", .known = xfer_params, .depths = {1, 4}, .nd = 2,
   .setup = xfer_setup, .encode = xfer_encode, .derive = xfer_derive, .check = xfer_check,
};

/* ---- W2.6 render.postfx ---- */

@interface GBPostfxState : NSObject
@property(nonatomic) uint32_t w, h, msaa;
@property(nonatomic, strong) id<MTLTexture> hdrMs, hdrRes, depthMs, finalTex;
@property(nonatomic, strong) NSArray<id<MTLTexture>> *bloom;
@property(nonatomic, strong) id<MTLSamplerState> linSampler;
@property(nonatomic, strong) id<MTLDepthStencilState> dsLess;
@property(nonatomic, strong) id<MTLRenderPipelineState> pScene, pDown, pUp, pTone;
@end
@implementation GBPostfxState @end

static id
postfx_setup(const struct gb_opts *o, char *err, size_t n)
{
   uint32_t w = 0, h = 0;
   if (!parse_res(gb_param(o, "res", "1440p"), &w, &h)) {
      snprintf(err, n, "res must be 720p, 1080p, 1440p or 2160p");
      return nil;
   }
   long msaa = gb_param_int(o, "msaa", 4);
   if (msaa != 1 && msaa != 4) {
      snprintf(err, n, "msaa must be 1 or 4");
      return nil;
   }
   GBPostfxState *st = [GBPostfxState new];
   st.w = w; st.h = h; st.msaa = (uint32_t)msaa;
   if (msaa == 4)
      st.hdrMs = tex_ex_opt(w, h, MTLPixelFormatRGBA16Float, 4, MTLStorageModeMemoryless, MTLTextureUsageRenderTarget, false);
   st.hdrRes = tex_ex_opt(w, h, MTLPixelFormatRGBA16Float, 1,
                          MTLStorageModePrivate, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead, true);
   st.depthMs = tex_ex_opt(w, h, MTLPixelFormatDepth32Float, (uint32_t)msaa, MTLStorageModeMemoryless, MTLTextureUsageRenderTarget, false);
   NSMutableArray<id<MTLTexture>> *bloom = [NSMutableArray arrayWithCapacity:GB_POSTFX_BLOOM_MIPS];
   uint32_t bw = w, bh = h;
   for (uint32_t i = 0; i < GB_POSTFX_BLOOM_MIPS; i++) {
      bw = bw > 1 ? bw / 2 : 1;
      bh = bh > 1 ? bh / 2 : 1;
      [bloom addObject:tex_ex_opt(bw, bh, MTLPixelFormatRGBA16Float, 1,
                                  MTLStorageModePrivate, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead, true)];
   }
   st.bloom = bloom;
   st.finalTex = tex_ex_opt(w, h, MTLPixelFormatRGBA8Unorm, 1,
                            MTLStorageModePrivate, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead, true);

   MTLSamplerDescriptor *sd = [MTLSamplerDescriptor new];
   sd.minFilter = MTLSamplerMinMagFilterLinear;
   sd.magFilter = MTLSamplerMinMagFilterLinear;
   sd.sAddressMode = MTLSamplerAddressModeClampToEdge;
   sd.tAddressMode = MTLSamplerAddressModeClampToEdge;
   st.linSampler = [g_dev newSamplerStateWithDescriptor:sd];

   MTLDepthStencilDescriptor *dsd = [MTLDepthStencilDescriptor new];
   dsd.depthCompareFunction = MTLCompareFunctionLess;
   dsd.depthWriteEnabled = YES;
   st.dsLess = [g_dev newDepthStencilStateWithDescriptor:dsd];

   NSError *merr = nil;
   MTLRenderPipelineDescriptor *sp = [MTLRenderPipelineDescriptor new];
   sp.vertexFunction = [g_lib newFunctionWithName:@"postfx_scene_vert"];
   sp.fragmentFunction = [g_lib newFunctionWithName:@"postfx_scene_frag"];
   sp.rasterSampleCount = st.msaa;
   sp.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
   sp.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
   st.pScene = [g_dev newRenderPipelineStateWithDescriptor:sp error:&merr];
   if (!st.pScene) gb_die("postfx scene pipe failed: %s", merr.localizedDescription.UTF8String);

   MTLRenderPipelineDescriptor *dp = [MTLRenderPipelineDescriptor new];
   dp.vertexFunction = [g_lib newFunctionWithName:@"fs_vert"];
   dp.fragmentFunction = [g_lib newFunctionWithName:@"postfx_down_frag"];
   dp.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
   st.pDown = [g_dev newRenderPipelineStateWithDescriptor:dp error:&merr];
   if (!st.pDown) gb_die("postfx down pipe failed: %s", merr.localizedDescription.UTF8String);

   MTLRenderPipelineDescriptor *up = [MTLRenderPipelineDescriptor new];
   up.vertexFunction = [g_lib newFunctionWithName:@"fs_vert"];
   up.fragmentFunction = [g_lib newFunctionWithName:@"postfx_up_frag"];
   up.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
   up.colorAttachments[0].blendingEnabled = YES;
   up.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorOne;
   up.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOne;
   up.colorAttachments[0].rgbBlendOperation = MTLBlendOperationAdd;
   up.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
   up.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorZero;
   up.colorAttachments[0].alphaBlendOperation = MTLBlendOperationAdd;
   st.pUp = [g_dev newRenderPipelineStateWithDescriptor:up error:&merr];
   if (!st.pUp) gb_die("postfx up pipe failed: %s", merr.localizedDescription.UTF8String);

   MTLRenderPipelineDescriptor *tp = [MTLRenderPipelineDescriptor new];
   tp.vertexFunction = [g_lib newFunctionWithName:@"fs_vert"];
   tp.fragmentFunction = [g_lib newFunctionWithName:@"postfx_tonemap_frag"];
   tp.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
   st.pTone = [g_dev newRenderPipelineStateWithDescriptor:tp error:&merr];
   if (!st.pTone) gb_die("postfx tone pipe failed: %s", merr.localizedDescription.UTF8String);
   return st;
}

static void
postfx_encode(id state, id<MTLCommandBuffer> cb, uint64_t k)
{
   (void)k;
   GBPostfxState *st = state;
   MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
   if (st.msaa == 4u) {
      rp.colorAttachments[0].texture = st.hdrMs;
      rp.colorAttachments[0].resolveTexture = st.hdrRes;
      rp.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
   } else {
      rp.colorAttachments[0].texture = st.hdrRes;
      rp.colorAttachments[0].storeAction = MTLStoreActionStore;
   }
   rp.colorAttachments[0].loadAction = MTLLoadActionClear;
   rp.colorAttachments[0].clearColor = MTLClearColorMake(0.04, 0.05, 0.08, 1.0);
   rp.depthAttachment.texture = st.depthMs;
   rp.depthAttachment.loadAction = MTLLoadActionClear;
   rp.depthAttachment.storeAction = MTLStoreActionDontCare;
   rp.depthAttachment.clearDepth = 1.0;
   id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
   [e setRenderPipelineState:st.pScene];
   [e setDepthStencilState:st.dsLess];
   [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:GB_POSTFX_QUADS * 6u];
   [e endEncoding];

   for (uint32_t i = 0; i < GB_POSTFX_BLOOM_MIPS; i++) {
      id<MTLTexture> dst = st.bloom[i];
      id<MTLTexture> src = (i == 0) ? st.hdrRes : st.bloom[i - 1u];
      MTLRenderPassDescriptor *drp = [MTLRenderPassDescriptor renderPassDescriptor];
      drp.colorAttachments[0].texture = dst;
      drp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
      drp.colorAttachments[0].storeAction = MTLStoreActionStore;
      id<MTLRenderCommandEncoder> de = [cb renderCommandEncoderWithDescriptor:drp];
      [de setRenderPipelineState:st.pDown];
      [de setFragmentTexture:src atIndex:0];
      [de setFragmentSamplerState:st.linSampler atIndex:0];
      struct { float iw, ih, siw, sih; uint32_t bp; } pc = {
         1.0f / (float)dst.width, 1.0f / (float)dst.height,
         1.0f / (float)src.width, 1.0f / (float)src.height, i == 0 ? 1u : 0u
      };
      [de setFragmentBytes:&pc length:sizeof(pc) atIndex:0];
      [de drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
      [de endEncoding];
   }

   for (int i = (int)GB_POSTFX_BLOOM_MIPS - 2; i >= 0; i--) {
      id<MTLTexture> dst = st.bloom[i];
      id<MTLTexture> src = st.bloom[i + 1];
      MTLRenderPassDescriptor *urp = [MTLRenderPassDescriptor renderPassDescriptor];
      urp.colorAttachments[0].texture = dst;
      urp.colorAttachments[0].loadAction = MTLLoadActionLoad;
      urp.colorAttachments[0].storeAction = MTLStoreActionStore;
      id<MTLRenderCommandEncoder> ue = [cb renderCommandEncoderWithDescriptor:urp];
      [ue setRenderPipelineState:st.pUp];
      [ue setFragmentTexture:src atIndex:0];
      [ue setFragmentSamplerState:st.linSampler atIndex:0];
      float pc[4] = {1.0f / (float)dst.width, 1.0f / (float)dst.height,
                     1.0f / (float)src.width, 1.0f / (float)src.height};
      [ue setFragmentBytes:pc length:sizeof(pc) atIndex:0];
      [ue drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
      [ue endEncoding];
   }

   MTLRenderPassDescriptor *trp = [MTLRenderPassDescriptor renderPassDescriptor];
   trp.colorAttachments[0].texture = st.finalTex;
   trp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
   trp.colorAttachments[0].storeAction = MTLStoreActionStore;
   id<MTLRenderCommandEncoder> te = [cb renderCommandEncoderWithDescriptor:trp];
   [te setRenderPipelineState:st.pTone];
   [te setFragmentTexture:st.hdrRes atIndex:0];
   [te setFragmentTexture:st.bloom[0] atIndex:1];
   [te setFragmentSamplerState:st.linSampler atIndex:0];
   float tpc[2] = {1.0f / (float)st.w, 1.0f / (float)st.h};
   [te setFragmentBytes:tpc length:sizeof(tpc) atIndex:0];
   [te drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
   [te endEncoding];
}

static void
postfx_derive(const struct gb_opts *o, struct gb_result *r, const struct gb_samples *us)
{
   uint32_t w = 2560, h = 1440;
   parse_res(gb_param(o, "res", "1440p"), &w, &h);
   gb_derive_rate(r, "fps", "fps", us, 1e6);
   gb_derive_rate(r, "gpix_s", "Gpix/s", us, (double)w * h / 1e3);
}

static void
postfx_check(id state, struct gb_check *chk)
{
   GBPostfxState *st = state;
   uint8_t *got = malloc((size_t)st.w * st.h * 4u);
   mtl_tex_readback(st.finalTex, got, st.w, st.h, 4u);
   gb_postfx_check_fb(got, st.w, st.h, chk);
   free(got);
}

static const char *const postfx_params[] = {"res", "msaa", NULL};
static const struct mtest t_render_postfx = {
   .name = "render.postfx", .known = postfx_params, .depths = {1, 2}, .nd = 2,
   .setup = postfx_setup, .encode = postfx_encode, .derive = postfx_derive, .check = postfx_check,
};

/* ---- render.pass_chain ---- */

@interface GBPassChainState : NSObject
@property(nonatomic) uint32_t kind, w, h, passes;
/* Not initTex: ARC treats an init-prefixed getter as init family and over-releases its result. */
@property(nonatomic, strong) id<MTLTexture> seedTex;
@property(nonatomic, strong) NSArray<id<MTLTexture>> *imgs;
@property(nonatomic, strong) id<MTLSamplerState> nearSampler;
@property(nonatomic, strong) id<MTLRenderPipelineState> pipe;
@property(nonatomic, strong) id<MTLBuffer> visBuf;
@property(nonatomic) uint32_t refCrc;
@end
@implementation GBPassChainState @end

static bool
parse_pass_chain_res_m(const char *s, uint32_t *w, uint32_t *h)
{
   if (!strcmp(s, "tiny")) *w = 60, *h = 33;
   else if (!strcmp(s, "small")) *w = 320, *h = 180;
   else if (!strcmp(s, "half")) *w = 960, *h = 540;
   else if (!strcmp(s, "1080p")) *w = 1920, *h = 1080;
   else return false;
   return true;
}

static uint16_t
pc_f32_to_f16_m(float f)
{
   uint32_t u;
   memcpy(&u, &f, sizeof(u));
   uint32_t sign = (u >> 16) & 0x8000u;
   int32_t exp = (int32_t)((u >> 23) & 0xffu) - 127 + 15;
   uint32_t mant = (u >> 13) & 0x3ffu;
   if (exp <= 0) return (uint16_t)sign;
   if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
   return (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
}

static id
pass_chain_setup(const struct gb_opts *o, char *err, size_t n)
{
   const char *kind_s = gb_param(o, "kind", "all_bar");
   uint32_t kind = 0;
   if (!strcmp(kind_s, "all_bar")) kind = 0;
   else if (!strcmp(kind_s, "frag_bar")) kind = 1;
   else if (!strcmp(kind_s, "indep")) kind = 2;
   else if (!strcmp(kind_s, "oq_bar")) kind = 3;
   else {
      snprintf(err, n, "kind must be all_bar, frag_bar, indep or oq_bar");
      return nil;
   }
   uint32_t w = 0, h = 0;
   if (!parse_pass_chain_res_m(gb_param(o, "res", "tiny"), &w, &h)) {
      snprintf(err, n, "res must be tiny, small, half or 1080p");
      return nil;
   }
   long passes = gb_param_int(o, "passes", 14);
   if (passes < 2 || passes > 64) {
      snprintf(err, n, "passes must be 2..64");
      return nil;
   }

   GBPassChainState *st = [GBPassChainState new];
   st.kind = kind; st.w = w; st.h = h; st.passes = (uint32_t)passes;
   st.seedTex = tex_ex_opt(w, h, MTLPixelFormatRGBA16Float, 1, MTLStorageModePrivate,
                           MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead, false);
   uint32_t nimgs = (kind == 2u) ? st.passes : 2u;
   NSMutableArray<id<MTLTexture>> *imgs = [NSMutableArray arrayWithCapacity:nimgs];
   MTLTextureUsage u = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
   bool tracked = (kind != 2u);
   for (uint32_t i = 0; i < nimgs; i++)
      [imgs addObject:tex_ex_opt(w, h, MTLPixelFormatRGBA16Float, 1, MTLStorageModePrivate, u, tracked)];
   st.imgs = imgs;

   id<MTLCommandQueue> q = new_queue(2);
   id<MTLCommandBuffer> cb = [q commandBuffer];
   MTLRenderPassDescriptor *crp = [MTLRenderPassDescriptor renderPassDescriptor];
   crp.colorAttachments[0].texture = st.seedTex;
   crp.colorAttachments[0].loadAction = MTLLoadActionClear;
   crp.colorAttachments[0].storeAction = MTLStoreActionStore;
   crp.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 1.0);
   id<MTLRenderCommandEncoder> ce = [cb renderCommandEncoderWithDescriptor:crp];
   [ce endEncoding];
   [cb commit];
   [cb waitUntilCompleted];

   MTLSamplerDescriptor *sd = [MTLSamplerDescriptor new];
   sd.minFilter = MTLSamplerMinMagFilterNearest;
   sd.magFilter = MTLSamplerMinMagFilterNearest;
   sd.sAddressMode = MTLSamplerAddressModeClampToEdge;
   sd.tAddressMode = MTLSamplerAddressModeClampToEdge;
   st.nearSampler = [g_dev newSamplerStateWithDescriptor:sd];

   NSError *merr = nil;
   MTLRenderPipelineDescriptor *rp = [MTLRenderPipelineDescriptor new];
   rp.vertexFunction = [g_lib newFunctionWithName:@"fs_vert"];
   rp.fragmentFunction = [g_lib newFunctionWithName:@"pass_chain_frag"];
   rp.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
   st.pipe = [g_dev newRenderPipelineStateWithDescriptor:rp error:&merr];
   if (!st.pipe) gb_die("pass_chain pipe failed: %s", merr.localizedDescription.UTF8String);

   if (kind == 3u)
      st.visBuf = [g_dev newBufferWithLength:(size_t)st.passes * 8u options:MTLResourceStorageModePrivate];

   size_t npix = (size_t)w * h;
   uint16_t *ref = malloc(npix * 8u);
   uint16_t rgb_h = pc_f32_to_f16_m((float)st.passes / 64.0f);
   for (size_t i = 0; i < npix; i++) {
      ref[i * 4u + 0u] = rgb_h;
      ref[i * 4u + 1u] = rgb_h;
      ref[i * 4u + 2u] = rgb_h;
      ref[i * 4u + 3u] = 0x3c00u;
   }
   st.refCrc = gb_crc32(ref, npix * 8u);
   free(ref);
   return st;
}

static void
pass_chain_encode(id state, id<MTLCommandBuffer> cb, uint64_t k)
{
   (void)k;
   GBPassChainState *st = state;
   bool indep = (st.kind == 2u);
   bool oq = (st.kind == 3u);
   for (uint32_t pass = 0; pass < st.passes; pass++) {
      id<MTLTexture> dst = indep ? st.imgs[pass] : st.imgs[pass & 1u];
      id<MTLTexture> src = (indep || pass == 0u) ? st.seedTex : st.imgs[(pass - 1u) & 1u];
      MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
      rp.colorAttachments[0].texture = dst;
      rp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
      rp.colorAttachments[0].storeAction = MTLStoreActionStore;
      if (oq)
         rp.visibilityResultBuffer = st.visBuf;
      id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
      [e setRenderPipelineState:st.pipe];
      [e setFragmentTexture:src atIndex:0];
      [e setFragmentSamplerState:st.nearSampler atIndex:0];
      float pc[4] = {1.0f / (float)st.w, 1.0f / (float)st.h,
                     1.0f, indep ? ((float)(pass + 1u) / 64.0f) : (1.0f / 64.0f)};
      [e setFragmentBytes:pc length:sizeof(pc) atIndex:0];
      if (oq)
         [e setVisibilityResultMode:MTLVisibilityResultModeBoolean offset:(NSUInteger)pass * 8u];
      [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
      if (oq)
         [e setVisibilityResultMode:MTLVisibilityResultModeDisabled offset:0];
      [e endEncoding];
   }
}

static void
pass_chain_derive(const struct gb_opts *o, struct gb_result *r, const struct gb_samples *us)
{
   long passes = gb_param_int(o, "passes", 14);
   gb_derive_rate(r, "kpass_s", "kpass/s", us, (double)passes * 1e3);
   struct gb_samples upp = {0};
   for (size_t i = 0; i < us->n; i++)
      gb_samples_push(&upp, us->v[i] / (double)passes);
   gb_result_metric(r, "us_per_pass", "us", true, &upp, false);
   gb_samples_free(&upp);
}

static void
pass_chain_check(id state, struct gb_check *chk)
{
   GBPassChainState *st = state;
   id<MTLTexture> finalTex = (st.kind == 2u) ? st.imgs[st.passes - 1u] : st.imgs[(st.passes - 1u) & 1u];
   size_t bytes = (size_t)st.w * st.h * 8u;
   uint8_t *got = malloc(bytes);
   mtl_tex_readback(finalTex, got, st.w, st.h, 8u);
   mtl_set_crc_check(chk, gb_crc32(got, bytes), st.refCrc);
   free(got);
}

static const char *const pass_chain_params[] = {"kind", "passes", "res", NULL};
static const struct mtest t_render_pass_chain = {
   .name = "render.pass_chain", .known = pass_chain_params, .depths = {1, 4}, .nd = 2,
   .setup = pass_chain_setup, .encode = pass_chain_encode, .derive = pass_chain_derive, .check = pass_chain_check,
};

/* ======================= game-derived benchmarks ======================= */

static bool
parse_game_res(const char *s, uint32_t *w, uint32_t *h)
{
   if (!strcmp(s, "native")) *w = 3024, *h = 1964;
   else if (!strcmp(s, "half")) *w = 1512, *h = 982;
   else if (!strcmp(s, "1080p")) *w = 1920, *h = 1080;
   else if (!strcmp(s, "720p")) *w = 1280, *h = 720;
   else return false;
   return true;
}

/* ---- compute.tile_reduce ---- */

@interface GBTileReduceState : NSObject
@property(nonatomic) uint32_t w, h, tile, tx, ty;
@property(nonatomic, strong) id<MTLComputePipelineState> cp;
@property(nonatomic, strong) id<MTLTexture> src;
@property(nonatomic, strong) NSMutableArray<id<MTLTexture>> *outputs;
@property(nonatomic, strong) id<MTLBuffer> poison;
@property(nonatomic) uint32_t *ref;
@property(nonatomic) uint32_t refCrc;
@end
@implementation GBTileReduceState
- (void)dealloc { free(_ref); }
@end

static id
tile_reduce_setup(const struct gb_opts *o, char *err, size_t n)
{
   const char *res_s = gb_param(o, "res", "native");
   long tile = gb_param_int(o, "tile", 16);
   uint32_t w = 0, h = 0;
   if (!parse_game_res(res_s, &w, &h)) {
      snprintf(err, n, "bad res %s (native|half|1080p|720p)", res_s);
      return nil;
   }
   if (tile != 8 && tile != 16 && tile != 32) {
      snprintf(err, n, "tile must be 8, 16 or 32");
      return nil;
   }
   GBTileReduceState *st = [GBTileReduceState new];
   st.w = w;
   st.h = h;
   st.tile = (uint32_t)tile;
   st.tx = (w + st.tile - 1) / st.tile;
   st.ty = (h + st.tile - 1) / st.tile;
   st.cp = cpipe(tile == 8 ? "tile_reduce8_main" : tile == 16 ? "tile_reduce16_main" : "tile_reduce32_main");
   if (st.cp.maxTotalThreadsPerThreadgroup < (NSUInteger)(tile * tile)) {
      snprintf(err, n, "pipeline allows %lu threads per threadgroup", (unsigned long)st.cp.maxTotalThreadsPerThreadgroup);
      return nil;
   }
   size_t bytes = (size_t)w * h * 4;
   id<MTLBuffer> stg = buf(bytes, true);
   gb_tile_reduce_fill_input(stg.contents, w, h);
   st.ref = malloc((size_t)st.tx * st.ty * 16);
   st.refCrc = gb_tile_reduce_ref(stg.contents, w, h, st.tile, st.ref);
   st.src = tex_ex(w, h, MTLPixelFormatR32Uint, 1, MTLStorageModePrivate, MTLTextureUsageShaderRead);
   st.outputs = [NSMutableArray array];
   st.poison = buf((size_t)st.tx * st.ty * 16, true);
   memset(st.poison.contents, 0xff, st.poison.length);
   id<MTLCommandQueue> q = [g_dev newCommandQueue];
   id<MTLCommandBuffer> cb = [q commandBuffer];
   id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
   [b copyFromBuffer:stg
            sourceOffset:0
       sourceBytesPerRow:(NSUInteger)w * 4
     sourceBytesPerImage:bytes
              sourceSize:MTLSizeMake(w, h, 1)
               toTexture:st.src
        destinationSlice:0
        destinationLevel:0
       destinationOrigin:MTLOriginMake(0, 0, 0)];
   [b endEncoding];
   [cb commit];
   [cb waitUntilCompleted];
   return st;
}

static void
tile_reduce_reset(id state, int count)
{
   GBTileReduceState *st = state;
   while ((int)st.outputs.count < count)
      [st.outputs addObject:tex_ex_opt(st.tx, st.ty, MTLPixelFormatRGBA32Uint, 1, MTLStorageModePrivate,
                                       MTLTextureUsageShaderWrite, true)];
   id<MTLCommandQueue> q = [g_dev newCommandQueue];
   id<MTLCommandBuffer> cb = [q commandBuffer];
   id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
   for (int i = 0; i < count; i++)
      [b copyFromBuffer:st.poison sourceOffset:0 sourceBytesPerRow:st.tx * 16 sourceBytesPerImage:st.poison.length
             sourceSize:MTLSizeMake(st.tx, st.ty, 1) toTexture:st.outputs[i] destinationSlice:0 destinationLevel:0
      destinationOrigin:MTLOriginMake(0, 0, 0)];
   [b endEncoding];
   [cb commit];
   [cb waitUntilCompleted];
   if (!cb_ok(cb)) gb_die("tile output initialization failed");
}

static void
tile_reduce_encode(id state, id<MTLCommandBuffer> cb, int output)
{
   GBTileReduceState *st = state;
   uint32_t pc[2] = {st.w, st.h};
   id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
   [e setComputePipelineState:st.cp];
   [e setTexture:st.src atIndex:0];
   [e setTexture:st.outputs[output] atIndex:1];
   [e setBytes:pc length:sizeof(pc) atIndex:0];
   [e dispatchThreadgroups:MTLSizeMake(st.tx, st.ty, 1) threadsPerThreadgroup:MTLSizeMake(st.tile, st.tile, 1)];
   [e endEncoding];
}

static void
tile_reduce_derive(const struct gb_opts *o, struct gb_result *r, const struct gb_samples *us)
{
   uint32_t w = 3024, h = 1964;
   parse_game_res(gb_param(o, "res", "native"), &w, &h);
   gb_derive_rate(r, "mpix_s", "Mpix/s", us, (double)w * h);
}

static void
tile_reduce_check(id state, int output, struct gb_check *chk)
{
   GBTileReduceState *st = state;
   size_t words = (size_t)st.tx * st.ty * 4;
   uint32_t *got = malloc(words * sizeof(uint32_t));
   mtl_tex_readback(st.outputs[output], got, st.tx, st.ty, 16u);
   gb_check_words(chk, got, st.ref, st.refCrc, words);
   free(got);
}

static const char *const tile_reduce_params[] = {"res", "tile", NULL};
static const struct mtest t_compute_tile_reduce = {
   .name = "compute.tile_reduce", .known = tile_reduce_params, .depths = {1, 4}, .nd = 2,
   .setup = tile_reduce_setup, .derive = tile_reduce_derive, .reset_outputs = tile_reduce_reset,
   .encode_output = tile_reduce_encode, .check_output = tile_reduce_check,
};

/* ---- compute.small_dispatches ---- */

@interface GBSmallDispatchState : NSObject
@property(nonatomic) uint32_t count, groups, pre;
@property(nonatomic, strong) id<MTLComputePipelineState> cp;
@property(nonatomic, strong) id<MTLBuffer> ubo;
@property(nonatomic, strong) NSMutableArray<id<MTLBuffer>> *outputs;
@property(nonatomic) size_t words;
@property(nonatomic) uint32_t *ref;
@property(nonatomic) uint32_t refCrc;
@end
@implementation GBSmallDispatchState
- (void)dealloc { free(_ref); }
@end

#define SMALL_DISPATCH_SEED 0x51u

static id
small_dispatch_setup(const struct gb_opts *o, char *err, size_t n)
{
   long count = gb_param_int(o, "count", 300);
   long groups = gb_param_int(o, "groups", 21);
   long pre = gb_param_int(o, "pre", 128);
   if (count < 1 || count > 4096) {
      snprintf(err, n, "count must be 1..4096");
      return nil;
   }
   if (groups < 1 || groups > 4096) {
      snprintf(err, n, "groups must be 1..4096");
      return nil;
   }
   if (pre != 0 && pre != 32 && pre != 128) {
      snprintf(err, n, "pre must be 0, 32 or 128");
      return nil;
   }
   GBSmallDispatchState *st = [GBSmallDispatchState new];
   st.count = (uint32_t)count;
   st.groups = (uint32_t)groups;
   st.pre = (uint32_t)pre;
   st.cp = cpipe(pre == 0 ? "small_dispatch_p0_main" : pre == 32 ? "small_dispatch_p32_main" : "small_dispatch_p128_main");
   st.words = (size_t)st.count * st.groups * 32;
   st.ubo = buf(64 * 16, true);
   gb_small_dispatch_fill_uniforms(st.ubo.contents);
   st.outputs = [NSMutableArray new];
   st.ref = malloc(st.words * 4);
   st.refCrc = gb_small_dispatch_ref(st.ubo.contents, st.pre, st.count, st.groups, SMALL_DISPATCH_SEED, st.ref);
   return st;
}

static void
small_dispatch_reset(id state, int count)
{
   GBSmallDispatchState *st = state;
   while ((int)st.outputs.count < count) [st.outputs addObject:buf(st.words * 4, true)];
   /* The queues are idle here and the buffers are shared with the CPU. */
   for (int i = 0; i < count; i++) memset(st.outputs[i].contents, 0xff, st.words * 4);
}

static void
small_dispatch_encode(id state, id<MTLCommandBuffer> cb, int output)
{
   GBSmallDispatchState *st = state;
   /* No barriers between the dispatches, as in the Vulkan row: a concurrent encoder. */
   id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
   [e setComputePipelineState:st.cp];
   [e setBuffer:st.ubo offset:0 atIndex:0];
   [e setBuffer:st.outputs[output] offset:0 atIndex:1];
   for (uint32_t d = 0; d < st.count; d++) {
      uint32_t pc[2] = {d * st.groups * 32, SMALL_DISPATCH_SEED};
      [e setBytes:pc length:sizeof(pc) atIndex:2];
      [e dispatchThreadgroups:MTLSizeMake(st.groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
   }
   [e endEncoding];
}

static void
small_dispatch_derive(const struct gb_opts *o, struct gb_result *r, const struct gb_samples *us)
{
   gb_derive_rate(r, "mdisp_s", "Mdispatch/s", us, (double)gb_param_int(o, "count", 300));
}

static void
small_dispatch_check(id state, int output, struct gb_check *chk)
{
   GBSmallDispatchState *st = state;
   gb_check_words(chk, st.outputs[output].contents, st.ref, st.refCrc, st.words);
}

static const char *const small_dispatch_params[] = {"count", "groups", "pre", NULL};
static const struct mtest t_compute_small_dispatches = {
   .name = "compute.small_dispatches", .known = small_dispatch_params, .depths = {1, 4}, .nd = 2,
   .setup = small_dispatch_setup, .derive = small_dispatch_derive, .reset_outputs = small_dispatch_reset,
   .encode_output = small_dispatch_encode, .check_output = small_dispatch_check,
};

/* ---- Cyberpunk 2077 representative Metal benchmarks ---- */

static bool
parse_cp_res_mtl(const char *s, uint32_t *w, uint32_t *h)
{
   if (!strcmp(s, "t2")) *w = 2560, *h = 1600;
   else if (!strcmp(s, "1080p")) *w = 1920, *h = 1080;
   else if (!strcmp(s, "half")) *w = 1280, *h = 800;
   else if (!strcmp(s, "2048")) *w = 2048, *h = 2048;
   else if (!strcmp(s, "small")) *w = 256, *h = 128;
   else return false;
   return true;
}

static id<MTLSamplerState>
cp_mtl_sampler(MTLSamplerAddressMode addr)
{
   MTLSamplerDescriptor *sd = [MTLSamplerDescriptor new];
   sd.minFilter = MTLSamplerMinMagFilterNearest;
   sd.magFilter = MTLSamplerMinMagFilterNearest;
   sd.mipFilter = MTLSamplerMipFilterNotMipmapped;
   sd.sAddressMode = addr;
   sd.tAddressMode = addr;
   sd.rAddressMode = addr;
   return [g_dev newSamplerStateWithDescriptor:sd];
}

static void
cp_mtl_upload_tex2d(id<MTLTexture> dst, const void *src, uint32_t w, uint32_t h, size_t bpp)
{
   size_t bytes = (size_t)w * h * bpp;
   id<MTLBuffer> stg = buf(bytes, true);
   memcpy(stg.contents, src, bytes);
   id<MTLCommandQueue> q = [g_dev newCommandQueue];
   id<MTLCommandBuffer> cb = [q commandBuffer];
   id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
   [b copyFromBuffer:stg sourceOffset:0 sourceBytesPerRow:(NSUInteger)w * bpp sourceBytesPerImage:bytes
          sourceSize:MTLSizeMake(w, h, 1) toTexture:dst destinationSlice:0 destinationLevel:0
   destinationOrigin:MTLOriginMake(0, 0, 0)];
   [b endEncoding];
   [cb commit];
   [cb waitUntilCompleted];
}

static id<MTLTexture>
cp_mtl_tex3d(uint32_t w, uint32_t h, uint32_t d, MTLPixelFormat fmt, MTLTextureUsage usage, bool tracked)
{
   MTLTextureDescriptor *td = [MTLTextureDescriptor new];
   td.textureType = MTLTextureType3D;
   td.pixelFormat = fmt;
   td.width = w;
   td.height = h;
   td.depth = d;
   td.storageMode = MTLStorageModePrivate;
   td.usage = usage;
   td.hazardTrackingMode = tracked ? MTLHazardTrackingModeTracked : MTLHazardTrackingModeUntracked;
   id<MTLTexture> t = [g_dev newTextureWithDescriptor:td];
   if (!t) gb_die("3D texture %ux%ux%u failed", w, h, d);
   return t;
}

static void
cp_mtl_tex3d_readback(id<MTLTexture> src, void *dst, uint32_t w, uint32_t h, uint32_t d, size_t bpp)
{
   size_t row = (size_t)w * bpp;
   size_t slice = row * h;
   size_t bytes = slice * d;
   id<MTLBuffer> stg = buf(bytes, true);
   id<MTLCommandQueue> q = [g_dev newCommandQueue];
   id<MTLCommandBuffer> cb = [q commandBuffer];
   id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
   [b copyFromTexture:src sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
           sourceSize:MTLSizeMake(w, h, d) toBuffer:stg destinationOffset:0
   destinationBytesPerRow:row destinationBytesPerImage:slice];
   [b endEncoding];
   [cb commit];
   [cb waitUntilCompleted];
   memcpy(dst, stg.contents, bytes);
}

/* ---- compute.volumetric_fog ---- */

@interface GBCpFogState : NSObject
@property(nonatomic) uint32_t wx, wy, wz, nlights;
@property(nonatomic, strong) id<MTLComputePipelineState> cp;
@property(nonatomic, strong) id<MTLBuffer> ubo, lightsBuf, poison;
@property(nonatomic, strong) id<MTLTexture> noiseTex, shadowTex, lutTex;
@property(nonatomic, strong) id<MTLSamplerState> smpRep, smpClamp;
@property(nonatomic, strong) NSMutableArray<id<MTLTexture>> *outputs;
@property(nonatomic) float *uboCpu;
@property(nonatomic) struct gb_cp_fog_light *lightsCpu;
@property(nonatomic) uint8_t *noiseCpu;
@property(nonatomic) float *shadowCpu;
@property(nonatomic) uint16_t *lutCpu;
@end
@implementation GBCpFogState
- (void)dealloc { free(_uboCpu); free(_lightsCpu); free(_noiseCpu); free(_shadowCpu); free(_lutCpu); }
@end

static bool
parse_fog_grid_mtl(const char *s, uint32_t *wx, uint32_t *wy, uint32_t *wz)
{
   if (!strcmp(s, "full")) { *wx = 320; *wy = 200; *wz = 96; return true; }
   if (!strcmp(s, "half")) { *wx = 160; *wy = 100; *wz = 48; return true; }
   return false;
}

static id
cp_fog_setup(const struct gb_opts *o, char *err, size_t n)
{
   uint32_t wx = 0, wy = 0, wz = 0;
   const char *grid_s = gb_param(o, "grid", "half");
   if (!parse_fog_grid_mtl(grid_s, &wx, &wy, &wz)) {
      snprintf(err, n, "bad grid %s (full|half)", grid_s);
      return nil;
   }
   long lights = gb_param_int(o, "lights", 12);
   if (lights < 1 || lights > (long)GB_CP_FOG_MAX_LIGHTS) {
      snprintf(err, n, "lights must be 1..%u", GB_CP_FOG_MAX_LIGHTS);
      return nil;
   }
   GBCpFogState *st = [GBCpFogState new];
   st.wx = wx; st.wy = wy; st.wz = wz; st.nlights = (uint32_t)lights;
   st.cp = cpipe("cp_fog_main");
   st.uboCpu = malloc(64u * 4u * sizeof(float));
   st.lightsCpu = malloc(GB_CP_FOG_MAX_LIGHTS * sizeof(struct gb_cp_fog_light));
   st.noiseCpu = malloc(32u * 32u * 16u * 4u);
   st.shadowCpu = malloc(128u * 128u * sizeof(float));
   st.lutCpu = malloc(64u * 64u * 4u * sizeof(uint16_t));
   gb_cp_fog_fill_inputs(st.uboCpu, st.lightsCpu, st.noiseCpu, st.shadowCpu, st.lutCpu);

   st.ubo = buf(64u * 4u * sizeof(float), true);
   memcpy(st.ubo.contents, st.uboCpu, 64u * 4u * sizeof(float));
   st.lightsBuf = buf(GB_CP_FOG_MAX_LIGHTS * sizeof(struct gb_cp_fog_light), false);
   mtl_buf_upload(st.lightsBuf, st.lightsCpu, GB_CP_FOG_MAX_LIGHTS * sizeof(struct gb_cp_fog_light));

   st.noiseTex = cp_mtl_tex3d(32, 32, 16, MTLPixelFormatRGBA8Unorm, MTLTextureUsageShaderRead, false);
   {
      size_t bytes = 32u * 32u * 16u * 4u;
      id<MTLBuffer> stg = buf(bytes, true);
      memcpy(stg.contents, st.noiseCpu, bytes);
      id<MTLCommandQueue> q = [g_dev newCommandQueue];
      id<MTLCommandBuffer> cb = [q commandBuffer];
      id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
      [b copyFromBuffer:stg sourceOffset:0 sourceBytesPerRow:32u * 4u sourceBytesPerImage:32u * 32u * 4u
             sourceSize:MTLSizeMake(32, 32, 16) toTexture:st.noiseTex destinationSlice:0 destinationLevel:0
      destinationOrigin:MTLOriginMake(0, 0, 0)];
      [b endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
   }
   st.shadowTex = tex_ex(128, 128, MTLPixelFormatR32Float, 1, MTLStorageModePrivate, MTLTextureUsageShaderRead);
   cp_mtl_upload_tex2d(st.shadowTex, st.shadowCpu, 128, 128, sizeof(float));
   st.lutTex = tex_ex(64, 64, MTLPixelFormatRGBA16Float, 1, MTLStorageModePrivate, MTLTextureUsageShaderRead);
   cp_mtl_upload_tex2d(st.lutTex, st.lutCpu, 64, 64, 8u);
   st.smpRep = cp_mtl_sampler(MTLSamplerAddressModeRepeat);
   st.smpClamp = cp_mtl_sampler(MTLSamplerAddressModeClampToEdge);
   st.outputs = [NSMutableArray array];
   st.poison = buf((size_t)wx * wy * wz * 8u, true);
   memset(st.poison.contents, 0xff, st.poison.length);
   return st;
}

static void
cp_fog_reset(id state, int count)
{
   GBCpFogState *st = state;
   while ((int)st.outputs.count < count)
      [st.outputs addObject:cp_mtl_tex3d(st.wx, st.wy, st.wz, MTLPixelFormatRGBA16Float,
                                         MTLTextureUsageShaderWrite, true)];
   size_t row = (size_t)st.wx * 8u;
   size_t slice = row * st.wy;
   id<MTLCommandQueue> q = [g_dev newCommandQueue];
   id<MTLCommandBuffer> cb = [q commandBuffer];
   id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
   for (int i = 0; i < count; i++)
      [b copyFromBuffer:st.poison sourceOffset:0 sourceBytesPerRow:row sourceBytesPerImage:slice
             sourceSize:MTLSizeMake(st.wx, st.wy, st.wz) toTexture:st.outputs[i]
       destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
   [b endEncoding];
   [cb commit];
   [cb waitUntilCompleted];
   if (!cb_ok(cb)) gb_die("volumetric_fog output poison failed");
}

static void
cp_fog_encode(id state, id<MTLCommandBuffer> cb, int output)
{
   GBCpFogState *st = state;
   uint32_t pc[4] = {st.wx, st.wy, st.wz, st.nlights};
   id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
   [e setComputePipelineState:st.cp];
   [e setBuffer:st.ubo offset:0 atIndex:0];
   [e setBuffer:st.lightsBuf offset:0 atIndex:1];
   [e setBytes:pc length:sizeof(pc) atIndex:2];
   [e setTexture:st.noiseTex atIndex:0];
   [e setTexture:st.shadowTex atIndex:1];
   [e setTexture:st.lutTex atIndex:2];
   [e setTexture:st.outputs[output] atIndex:3];
   [e setSamplerState:st.smpRep atIndex:0];
   [e setSamplerState:st.smpClamp atIndex:1];
   [e dispatchThreadgroups:MTLSizeMake((st.wx + 3u) / 4u, (st.wy + 3u) / 4u, (st.wz + 3u) / 4u)
     threadsPerThreadgroup:MTLSizeMake(4, 4, 4)];
   [e endEncoding];
}

static void
cp_fog_derive(const struct gb_opts *o, struct gb_result *r, const struct gb_samples *us)
{
   uint32_t wx = 160, wy = 100, wz = 48;
   parse_fog_grid_mtl(gb_param(o, "grid", "half"), &wx, &wy, &wz);
   gb_derive_rate(r, "mvox_s", "Mfroxel/s", us, (double)wx * wy * wz);
}

static void
cp_fog_check(id state, int output, struct gb_check *chk)
{
   GBCpFogState *st = state;
   size_t bytes = (size_t)st.wx * st.wy * st.wz * 8u;
   uint16_t *got = malloc(bytes);
   cp_mtl_tex3d_readback(st.outputs[output], got, st.wx, st.wy, st.wz, 8u);
   gb_cp_fog_check(chk, got, st.wx, st.wy, st.wz, st.nlights,
                   st.uboCpu, st.lightsCpu, st.noiseCpu, st.shadowCpu, st.lutCpu);
   free(got);
}

static const char *const cp_fog_params[] = {"grid", "lights", NULL};
static const struct mtest t_compute_volumetric_fog = {
   .name = "compute.volumetric_fog", .known = cp_fog_params, .depths = {1, 4}, .nd = 2,
   .setup = cp_fog_setup, .derive = cp_fog_derive, .reset_outputs = cp_fog_reset,
   .encode_output = cp_fog_encode, .check_output = cp_fog_check,
};

/* ---- compute.tiled_lighting ---- */

#define CP_LIGHT_SEED_MTL 0x37u

@interface GBCpLightState : NSObject
@property(nonatomic) uint32_t w, h, tx, ty, steps;
@property(nonatomic) bool chained;
@property(nonatomic, strong) id<MTLComputePipelineState> cpLight, cpClassify;
@property(nonatomic, strong) id<MTLTexture> depthTex, normTex, albedoTex;
@property(nonatomic, strong) id<MTLSamplerState> smp;
@property(nonatomic, strong) id<MTLBuffer> lightsBuf, poison;
@property(nonatomic, strong) NSMutableArray<id<MTLTexture>> *outputs;
@property(nonatomic, strong) NSMutableArray<id<MTLBuffer>> *maskBufs;
@property(nonatomic) float *depthCpu, *lightsCpu;
@property(nonatomic) uint8_t *normCpu, *albedoCpu;
@property(nonatomic) uint32_t *masksCpu;
@end
@implementation GBCpLightState
- (void)dealloc { free(_depthCpu); free(_lightsCpu); free(_normCpu); free(_albedoCpu); free(_masksCpu); }
@end

static id
cp_light_setup(const struct gb_opts *o, char *err, size_t n)
{
   const char *res_s = gb_param(o, "res", "t2");
   const char *mode_s = gb_param(o, "mode", "direct");
   long steps = gb_param_int(o, "steps", 16);
   uint32_t w = 0, h = 0;
   if (!parse_cp_res_mtl(res_s, &w, &h) || !strcmp(res_s, "small") || !strcmp(res_s, "2048")) {
      snprintf(err, n, "bad res %s (t2|1080p|half)", res_s);
      return nil;
   }
   bool chained = false;
   if (!strcmp(mode_s, "direct")) chained = false;
   else if (!strcmp(mode_s, "chained")) chained = true;
   else {
      snprintf(err, n, "mode must be direct or chained");
      return nil;
   }
   if (steps < 4 || steps > 64) {
      snprintf(err, n, "steps must be 4..64");
      return nil;
   }
   GBCpLightState *st = [GBCpLightState new];
   st.w = w; st.h = h; st.tx = (w + 7u) >> 3; st.ty = (h + 7u) >> 3;
   st.steps = (uint32_t)steps; st.chained = chained;
   st.cpLight = cpipe("cp_light_main");
   if (chained) st.cpClassify = cpipe("cp_light_classify_main");

   st.depthCpu = malloc(256u * 256u * sizeof(float));
   st.normCpu = malloc(256u * 256u * 4u);
   st.albedoCpu = malloc(256u * 256u * 4u);
   st.lightsCpu = malloc(GB_CP_LIGHT_COUNT * 8u * sizeof(float));
   st.masksCpu = malloc((size_t)st.tx * st.ty * sizeof(uint32_t));
   gb_cp_light_fill_inputs(st.depthCpu, st.normCpu, st.albedoCpu, st.lightsCpu,
                           st.masksCpu, st.tx, st.ty, CP_LIGHT_SEED_MTL);

   st.depthTex = tex_ex(256, 256, MTLPixelFormatR32Float, 1, MTLStorageModePrivate, MTLTextureUsageShaderRead);
   cp_mtl_upload_tex2d(st.depthTex, st.depthCpu, 256, 256, sizeof(float));
   st.normTex = tex_ex(256, 256, MTLPixelFormatRGBA8Unorm, 1, MTLStorageModePrivate, MTLTextureUsageShaderRead);
   cp_mtl_upload_tex2d(st.normTex, st.normCpu, 256, 256, 4u);
   st.albedoTex = tex_ex(256, 256, MTLPixelFormatRGBA8Unorm, 1, MTLStorageModePrivate, MTLTextureUsageShaderRead);
   cp_mtl_upload_tex2d(st.albedoTex, st.albedoCpu, 256, 256, 4u);
   st.smp = cp_mtl_sampler(MTLSamplerAddressModeRepeat);
   st.lightsBuf = buf(GB_CP_LIGHT_COUNT * 8u * sizeof(float), false);
   mtl_buf_upload(st.lightsBuf, st.lightsCpu, GB_CP_LIGHT_COUNT * 8u * sizeof(float));

   st.outputs = [NSMutableArray array];
   st.maskBufs = [NSMutableArray array];
   st.poison = buf((size_t)w * h * 8u, true);
   memset(st.poison.contents, 0xff, st.poison.length);
   return st;
}

static void
cp_light_reset(id state, int count)
{
   GBCpLightState *st = state;
   size_t mbytes = (size_t)st.tx * st.ty * sizeof(uint32_t);
   while ((int)st.outputs.count < count) {
      [st.outputs addObject:tex_ex_opt(st.w, st.h, MTLPixelFormatRGBA16Float, 1,
                                       MTLStorageModePrivate, MTLTextureUsageShaderWrite, true)];
      id<MTLBuffer> mb = buf_tracked(mbytes, false);
      if (!st.chained)
         mtl_buf_upload(mb, st.masksCpu, mbytes);
      [st.maskBufs addObject:mb];
   }
   id<MTLCommandQueue> q = [g_dev newCommandQueue];
   id<MTLCommandBuffer> cb = [q commandBuffer];
   id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
   for (int i = 0; i < count; i++) {
      [b copyFromBuffer:st.poison sourceOffset:0 sourceBytesPerRow:(NSUInteger)st.w * 8u
    sourceBytesPerImage:st.poison.length sourceSize:MTLSizeMake(st.w, st.h, 1)
              toTexture:st.outputs[i] destinationSlice:0 destinationLevel:0
      destinationOrigin:MTLOriginMake(0, 0, 0)];
      if (st.chained)
         [b fillBuffer:st.maskBufs[i] range:NSMakeRange(0, mbytes) value:0xff];
   }
   [b endEncoding];
   [cb commit];
   [cb waitUntilCompleted];
   if (!cb_ok(cb)) gb_die("tiled_lighting output poison failed");
}

static void
cp_light_encode(id state, id<MTLCommandBuffer> cb, int output)
{
   GBCpLightState *st = state;
   id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
   if (st.chained) {
      uint32_t cpc[4] = {st.tx, st.ty, GB_CP_LIGHT_COUNT, CP_LIGHT_SEED_MTL};
      [e setComputePipelineState:st.cpClassify];
      [e setBuffer:st.lightsBuf offset:0 atIndex:0];
      [e setBuffer:st.maskBufs[output] offset:0 atIndex:1];
      [e setBytes:cpc length:sizeof(cpc) atIndex:2];
      [e dispatchThreadgroups:MTLSizeMake((st.tx * st.ty + 63u) / 64u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
   }
   uint32_t lpc[4] = {st.w, st.h, st.steps, CP_LIGHT_SEED_MTL};
   [e setComputePipelineState:st.cpLight];
   [e setTexture:st.depthTex atIndex:0];
   [e setTexture:st.normTex atIndex:1];
   [e setTexture:st.albedoTex atIndex:2];
   [e setTexture:st.outputs[output] atIndex:3];
   [e setSamplerState:st.smp atIndex:0];
   [e setBuffer:st.maskBufs[output] offset:0 atIndex:0];
   [e setBuffer:st.lightsBuf offset:0 atIndex:1];
   [e setBytes:lpc length:sizeof(lpc) atIndex:2];
   [e dispatchThreadgroups:MTLSizeMake(st.tx, st.ty, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
   [e endEncoding];
}

static void
cp_light_derive(const struct gb_opts *o, struct gb_result *r, const struct gb_samples *us)
{
   uint32_t w = 2560, h = 1600;
   parse_cp_res_mtl(gb_param(o, "res", "t2"), &w, &h);
   gb_derive_rate(r, "mpix_s", "Mpix/s", us, (double)w * h);
}

static void
cp_light_check(id state, int output, struct gb_check *chk)
{
   GBCpLightState *st = state;
   size_t bytes = (size_t)st.w * st.h * 8u;
   uint16_t *got = malloc(bytes);
   mtl_tex_readback(st.outputs[output], got, st.w, st.h, 8u);
   gb_cp_light_check(chk, got, st.w, st.h, st.steps, CP_LIGHT_SEED_MTL,
                     st.depthCpu, st.normCpu, st.albedoCpu, st.lightsCpu, st.masksCpu);
   free(got);
}

static const char *const cp_light_params[] = {"res", "steps", "mode", NULL};
static const struct mtest t_compute_tiled_lighting = {
   .name = "compute.tiled_lighting", .known = cp_light_params, .depths = {1, 4}, .nd = 2,
   .setup = cp_light_setup, .derive = cp_light_derive, .reset_outputs = cp_light_reset,
   .encode_output = cp_light_encode, .check_output = cp_light_check,
};

/* ---- render.gbuf_opaque ---- */

@interface GBCpGbufState : NSObject
@property(nonatomic) uint32_t w, h, passes, draws;
@property(nonatomic) uint64_t lastK;
@property(nonatomic, strong) NSArray<id<MTLTexture>> *rts;
@property(nonatomic, strong) id<MTLTexture> depthTex, normTex, roughTex, albedoTex;
@property(nonatomic, strong) id<MTLSamplerState> smp;
@property(nonatomic, strong) id<MTLDepthStencilState> dsLE;
@property(nonatomic, strong) id<MTLRenderPipelineState> rp;
@property(nonatomic) uint8_t *normCpu, *roughCpu, *albedoCpu;
@end
@implementation GBCpGbufState
- (void)dealloc { free(_normCpu); free(_roughCpu); free(_albedoCpu); }
@end

static id
cp_gbuf_setup(const struct gb_opts *o, char *err, size_t n)
{
   const char *res_s = gb_param(o, "res", "1080p");
   long passes = gb_param_int(o, "passes", 6);
   long draws = gb_param_int(o, "draws", 240);
   uint32_t w = 0, h = 0;
   if (!parse_cp_res_mtl(res_s, &w, &h) || !strcmp(res_s, "small") || !strcmp(res_s, "2048")) {
      snprintf(err, n, "bad res %s (t2|1080p|half)", res_s);
      return nil;
   }
   if (passes < 1 || passes > 16) {
      snprintf(err, n, "passes must be 1..16");
      return nil;
   }
   if (draws < passes || draws > 1200) {
      snprintf(err, n, "draws must be passes..1200");
      return nil;
   }
   GBCpGbufState *st = [GBCpGbufState new];
   st.w = w; st.h = h; st.passes = (uint32_t)passes; st.draws = (uint32_t)draws;
   st.normCpu = malloc(64u * 64u * 4u);
   st.roughCpu = malloc(64u * 64u * 4u);
   st.albedoCpu = malloc(64u * 64u * 4u);
   gb_cp_gbuf_fill_inputs(st.normCpu, st.roughCpu, st.albedoCpu);

   const MTLPixelFormat fmts[4] = {
      MTLPixelFormatRGB10A2Unorm, MTLPixelFormatRGB10A2Unorm,
      MTLPixelFormatRGBA8Unorm, MTLPixelFormatRG16Float,
   };
   NSMutableArray<id<MTLTexture>> *rts = [NSMutableArray arrayWithCapacity:4];
   for (int i = 0; i < 4; i++)
      [rts addObject:tex_ex_opt(w, h, fmts[i], 1, MTLStorageModePrivate, MTLTextureUsageRenderTarget, true)];
   st.rts = rts;
   st.depthTex = tex_ex_opt(w, h, MTLPixelFormatDepth32Float, 1, MTLStorageModePrivate,
                            MTLTextureUsageRenderTarget, true);

   st.normTex = tex_ex(64, 64, MTLPixelFormatRGBA8Unorm, 1, MTLStorageModePrivate, MTLTextureUsageShaderRead);
   cp_mtl_upload_tex2d(st.normTex, st.normCpu, 64, 64, 4u);
   st.roughTex = tex_ex(64, 64, MTLPixelFormatRGBA8Unorm, 1, MTLStorageModePrivate, MTLTextureUsageShaderRead);
   cp_mtl_upload_tex2d(st.roughTex, st.roughCpu, 64, 64, 4u);
   st.albedoTex = tex_ex(64, 64, MTLPixelFormatRGBA8Unorm, 1, MTLStorageModePrivate, MTLTextureUsageShaderRead);
   cp_mtl_upload_tex2d(st.albedoTex, st.albedoCpu, 64, 64, 4u);
   st.smp = cp_mtl_sampler(MTLSamplerAddressModeRepeat);

   MTLDepthStencilDescriptor *dsd = [MTLDepthStencilDescriptor new];
   dsd.depthCompareFunction = MTLCompareFunctionLessEqual;
   dsd.depthWriteEnabled = YES;
   st.dsLE = [g_dev newDepthStencilStateWithDescriptor:dsd];

   NSError *merr = nil;
   MTLRenderPipelineDescriptor *rpd = [MTLRenderPipelineDescriptor new];
   rpd.vertexFunction = [g_lib newFunctionWithName:@"cp_gbuf_vs"];
   rpd.fragmentFunction = [g_lib newFunctionWithName:@"cp_gbuf_fs"];
   for (int i = 0; i < 4; i++) rpd.colorAttachments[i].pixelFormat = fmts[i];
   rpd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
   st.rp = [g_dev newRenderPipelineStateWithDescriptor:rpd error:&merr];
   if (!st.rp) gb_die("cp_gbuf pipe failed: %s", merr.localizedDescription.UTF8String);
   return st;
}

static void
cp_gbuf_encode(id state, id<MTLCommandBuffer> cb, uint64_t k)
{
   GBCpGbufState *st = state;
   st.lastK = k;
   uint32_t seed = (uint32_t)(k & 15u);
   for (uint32_t pass = 0; pass < st.passes; pass++) {
      MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
      for (int i = 0; i < 4; i++) {
         rpd.colorAttachments[i].texture = st.rts[i];
         rpd.colorAttachments[i].loadAction = pass == 0 ? MTLLoadActionClear : MTLLoadActionLoad;
         rpd.colorAttachments[i].storeAction = MTLStoreActionStore;
         rpd.colorAttachments[i].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
      }
      rpd.depthAttachment.texture = st.depthTex;
      rpd.depthAttachment.loadAction = pass == 0 ? MTLLoadActionClear : MTLLoadActionLoad;
      rpd.depthAttachment.storeAction = MTLStoreActionStore;
      rpd.depthAttachment.clearDepth = 1.0;

      id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rpd];
      [e setRenderPipelineState:st.rp];
      [e setDepthStencilState:st.dsLE];
      [e setFragmentTexture:st.normTex atIndex:0];
      [e setFragmentTexture:st.roughTex atIndex:1];
      [e setFragmentTexture:st.albedoTex atIndex:2];
      [e setFragmentSamplerState:st.smp atIndex:0];
      uint32_t d0 = (pass * st.draws) / st.passes;
      uint32_t d1 = ((pass + 1u) * st.draws) / st.passes;
      for (uint32_t d = d0; d < d1; d++) {
         uint32_t pc[4] = {d, (d + seed) & 3u, seed, 0u};
         [e setVertexBytes:pc length:sizeof(pc) atIndex:0];
         [e setFragmentBytes:pc length:sizeof(pc) atIndex:0];
         [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
      }
      [e endEncoding];
   }
}

static void
cp_gbuf_derive(const struct gb_opts *o, struct gb_result *r, const struct gb_samples *us)
{
   uint32_t w = 1920, h = 1080;
   parse_cp_res_mtl(gb_param(o, "res", "1080p"), &w, &h);
   long passes = gb_param_int(o, "passes", 6);
   gb_derive_rate(r, "mpix_s", "Mpix/s", us, (double)w * h);
   struct gb_samples per = {0};
   for (size_t i = 0; i < us->n; i++)
      gb_samples_push(&per, us->v[i] / (double)passes);
   gb_result_metric(r, "us_per_pass", "us", true, &per, false);
   gb_samples_free(&per);
}

static void
cp_gbuf_check(id state, struct gb_check *chk)
{
   GBCpGbufState *st = state;
   size_t npix = (size_t)st.w * st.h;
   uint8_t *rt2 = malloc(npix * 4u);
   uint16_t *rt3 = malloc(npix * 4u);
   mtl_tex_readback(st.rts[2], rt2, st.w, st.h, 4u);
   mtl_tex_readback(st.rts[3], rt3, st.w, st.h, 4u);
   gb_cp_gbuf_check(chk, rt2, rt3, st.w, st.h, st.draws, (uint32_t)(st.lastK & 15u),
                    st.normCpu, st.roughCpu, st.albedoCpu);
   free(rt2);
   free(rt3);
}

static const char *const cp_gbuf_params[] = {"res", "passes", "draws", NULL};
static const struct mtest t_render_gbuf_opaque = {
   .name = "render.gbuf_opaque", .known = cp_gbuf_params, .depths = {1, 2}, .nd = 2,
   .setup = cp_gbuf_setup, .encode = cp_gbuf_encode, .derive = cp_gbuf_derive, .check = cp_gbuf_check,
};

/* ---- render.depth_clear_load ---- */

enum cp_mtl_dmode { CP_MTL_SAME_CB = 0, CP_MTL_MULTI_CB, CP_MTL_CLEAR_OP };

@interface GBCpDepthState : NSObject
@property(nonatomic) uint32_t w, h, passes;
@property(nonatomic) bool isD16;
@property(nonatomic) enum cp_mtl_dmode mode;
@property(nonatomic) uint64_t lastK;
@property(nonatomic, strong) NSArray<id<MTLTexture>> *depths;
@property(nonatomic, strong) id<MTLDepthStencilState> dsLess;
@property(nonatomic, strong) id<MTLRenderPipelineState> rp;
@end
@implementation GBCpDepthState @end

static id
cp_depth_setup_common(const struct gb_opts *opts, char *err, size_t n)
{
   const char *res_s = gb_param(opts, "res", "2048");
   const char *fmt_s = gb_param(opts, "fmt", "d32f");
   const char *mode_s = gb_param(opts, "mode", "same_cb");
   long passes = gb_param_int(opts, "passes", 6);
   uint32_t w = 0, h = 0;
   if (!parse_cp_res_mtl(res_s, &w, &h) || !strcmp(res_s, "small") || !strcmp(res_s, "half")) {
      snprintf(err, n, "bad res %s (t2|1080p|2048)", res_s);
      return nil;
   }
   bool is_d16 = false;
   if (!strcmp(fmt_s, "d32f")) is_d16 = false;
   else if (!strcmp(fmt_s, "d16")) is_d16 = true;
   else { snprintf(err, n, "fmt must be d32f or d16"); return nil; }
   enum cp_mtl_dmode mode;
   if (!strcmp(mode_s, "same_cb")) mode = CP_MTL_SAME_CB;
   else if (!strcmp(mode_s, "multi_cb")) mode = CP_MTL_MULTI_CB;
   else if (!strcmp(mode_s, "clear_op")) mode = CP_MTL_CLEAR_OP;
   else { snprintf(err, n, "mode must be same_cb, multi_cb or clear_op"); return nil; }
   if (passes < 1 || passes > 12) { snprintf(err, n, "passes must be 1..12"); return nil; }

   GBCpDepthState *st = [GBCpDepthState new];
   st.w = w; st.h = h; st.passes = (uint32_t)passes; st.isD16 = is_d16; st.mode = mode;
   MTLPixelFormat dfmt = is_d16 ? MTLPixelFormatDepth16Unorm : MTLPixelFormatDepth32Float;
   NSMutableArray<id<MTLTexture>> *arr = [NSMutableArray arrayWithCapacity:passes];
   for (uint32_t i = 0; i < st.passes; i++)
      [arr addObject:tex_ex_opt(w, h, dfmt, 1, MTLStorageModePrivate, MTLTextureUsageRenderTarget, true)];
   st.depths = arr;

   MTLDepthStencilDescriptor *dsd = [MTLDepthStencilDescriptor new];
   dsd.depthCompareFunction = MTLCompareFunctionLess;
   dsd.depthWriteEnabled = YES;
   st.dsLess = [g_dev newDepthStencilStateWithDescriptor:dsd];

   NSError *merr = nil;
   MTLRenderPipelineDescriptor *rpd = [MTLRenderPipelineDescriptor new];
   rpd.vertexFunction = [g_lib newFunctionWithName:@"cp_depth_vs"];
   rpd.fragmentFunction = nil;
   rpd.depthAttachmentPixelFormat = dfmt;
   st.rp = [g_dev newRenderPipelineStateWithDescriptor:rpd error:&merr];
   if (!st.rp) gb_die("cp_depth pipe failed: %s", merr.localizedDescription.UTF8String);
   return st;
}

static void
cp_depth_encode_one(GBCpDepthState *st, id<MTLCommandBuffer> cb, uint32_t i, MTLLoadAction load, float quad_z)
{
   MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
   rpd.depthAttachment.texture = st.depths[i];
   rpd.depthAttachment.loadAction = load;
   rpd.depthAttachment.storeAction = MTLStoreActionStore;
   rpd.depthAttachment.clearDepth = 1.0;
   id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rpd];
   [e setRenderPipelineState:st.rp];
   [e setDepthStencilState:st.dsLess];
   [e setVertexBytes:&quad_z length:sizeof(quad_z) atIndex:0];
   [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
   [e endEncoding];
}

static void
cp_depth_encode_clear(GBCpDepthState *st, id<MTLCommandBuffer> cb, uint32_t i)
{
   MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
   rpd.depthAttachment.texture = st.depths[i];
   rpd.depthAttachment.loadAction = MTLLoadActionClear;
   rpd.depthAttachment.storeAction = MTLStoreActionStore;
   rpd.depthAttachment.clearDepth = 1.0;
   id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rpd];
   [e endEncoding];
}

static void
cp_depth_encode(id state, id<MTLCommandBuffer> cb, uint64_t k)
{
   GBCpDepthState *st = state;
   st.lastK = k;
   float quad_z = 0.25f + 0.0625f * (float)(k & 3u);
   for (uint32_t i = 0; i < st.passes; i++) {
      if (st.mode == CP_MTL_CLEAR_OP) {
         cp_depth_encode_one(st, cb, i, MTLLoadActionClear, quad_z);
      } else {
         cp_depth_encode_clear(st, cb, i);
         cp_depth_encode_one(st, cb, i, MTLLoadActionLoad, quad_z);
      }
   }
}

static void
cp_depth_derive(const struct gb_opts *o, struct gb_result *r, const struct gb_samples *us)
{
   long passes = gb_param_int(o, "passes", 6);
   struct gb_samples per = {0};
   for (size_t i = 0; i < us->n; i++)
      gb_samples_push(&per, us->v[i] / (double)passes);
   gb_result_metric(r, "us_per_pass", "us", true, &per, false);
   gb_samples_free(&per);
}

static void
cp_depth_check_z(GBCpDepthState *st, float quad_z, struct gb_check *chk)
{
   id<MTLTexture> target = st.depths[st.passes - 1u];
   size_t npix = (size_t)st.w * st.h;
   if (st.isD16) {
      uint16_t *got = malloc(npix * sizeof(uint16_t));
      mtl_tex_readback(target, got, st.w, st.h, sizeof(uint16_t));
      gb_cp_depth_check_d16(chk, got, st.w, st.h, quad_z, 1.0f);
      free(got);
   } else {
      float *got = malloc(npix * sizeof(float));
      mtl_tex_readback(target, got, st.w, st.h, sizeof(float));
      gb_cp_depth_check_d32f(chk, got, st.w, st.h, quad_z, 1.0f);
      free(got);
   }
}

static void
cp_depth_check(id state, struct gb_check *chk)
{
   GBCpDepthState *st = state;
   cp_depth_check_z(st, 0.25f + 0.0625f * (float)(st.lastK & 3u), chk);
}

static const char *const cp_depth_params[] = {"fmt", "res", "mode", "passes", NULL};
static const struct mtest t_render_depth_clear_load = {
   .name = "render.depth_clear_load", .known = cp_depth_params, .depths = {1, 2}, .nd = 2,
   .setup = cp_depth_setup_common, .encode = cp_depth_encode, .derive = cp_depth_derive, .check = cp_depth_check,
};

static int
run_depth_multi_cb_mtl(const struct gb_opts *o)
{
   ctx_init();
   char err[128] = "";
   GBCpDepthState *st = cp_depth_setup_common(o, err, sizeof(err));
   if (!st) {
      gb_result_simple(o, o->mode, 1, NULL, "fail", err);
      return 0;
   }
   const int def_depths[2] = {1, 2};
   const int *depths = o->ndepths ? o->depths : def_depths;
   int nd = o->ndepths ? o->ndepths : 2;
   if (o->mode != GB_MODE_QUEUE) {
      for (int i = 0; i < nd; i++)
         gb_result_simple(o, o->mode, depths[i], NULL, "skip",
                          "render.depth_clear_load mode=multi_cb supports mode=queue only");
      return 0;
   }
   uint64_t W = (uint64_t)o->warmup_ms * 1000000ull;
   uint64_t R = (uint64_t)o->run_ms * 1000000ull;
   for (int di = 0; di < nd; di++) {
      int depth = depths[di];
      if (depth < 1 || depth > 8) {
         gb_result_simple(o, o->mode, depth, NULL, "skip", "depth must be 1..8");
         continue;
      }
      id<MTLCommandQueue> q = new_queue(depth * (int)st.passes * 2 + 16);
      NSMutableArray *slot_last = [NSMutableArray arrayWithCapacity:depth];
      for (int s = 0; s < depth; s++) [slot_last addObject:[NSNull null]];
      uint64_t slot_sub_ns[8] = {0};
      struct gb_pass pass = {.nwin = o->runs, .win_s = (double)R / 1e9};
      uint64_t t0 = gb_now_ns(), tm0 = t0 + W, t_end = tm0 + (uint64_t)o->runs * R;
      uint64_t k = 0;

      for (;;) {
         int s = (int)(k % (uint64_t)depth);
         if (slot_last[s] != [NSNull null]) {
            id<MTLCommandBuffer> prev = slot_last[s];
            [prev waitUntilCompleted];
            uint64_t done_ns = gb_now_ns();
            if (done_ns >= tm0 && done_ns < t_end) {
               int widx = (int)((done_ns - tm0) / R);
               if (widx >= 0 && widx < pass.nwin) pass.win_count[widx]++;
               gb_samples_push(&pass.latency, (double)(done_ns - slot_sub_ns[s]) / 1e3);
               pass.submits++;
            }
            if (done_ns >= t_end) break;
         }
         float quad_z = 0.25f + 0.0625f * (float)(k & 3u);
         uint64_t tr0 = gb_now_ns();
         id<MTLCommandBuffer> last_cb = nil;
         @autoreleasepool {
            NSMutableArray<id<MTLCommandBuffer>> *batch = [NSMutableArray arrayWithCapacity:st.passes * 2u];
            for (uint32_t i = 0; i < st.passes; i++) {
               id<MTLCommandBuffer> cb1 = new_cb(q);
               cp_depth_encode_clear(st, cb1, i);
               id<MTLCommandBuffer> cb2 = new_cb(q);
               cp_depth_encode_one(st, cb2, i, MTLLoadActionLoad, quad_z);
               [batch addObject:cb1];
               [batch addObject:cb2];
            }
            uint64_t tr1 = gb_now_ns();
            for (id<MTLCommandBuffer> b in batch) [b commit];
            uint64_t ts1 = gb_now_ns();
            last_cb = batch.lastObject;
            slot_sub_ns[s] = tr1;
            if (ts1 >= tm0 && ts1 < t_end) {
               gb_samples_push(&pass.record_cpu, (double)(tr1 - tr0) / 1e3);
               gb_samples_push(&pass.submit_cpu, (double)(ts1 - tr1) / 1e3);
            }
         }
         slot_last[s] = last_cb;
         k++;
      }
      for (int s = 0; s < depth; s++)
         if (slot_last[s] != [NSNull null]) [(id<MTLCommandBuffer>)slot_last[s] waitUntilCompleted];

      struct gb_result res;
      gb_result_begin(&res, o, GB_MODE_QUEUE, depth, NULL);
      gb_result_run_info(&res, o->warmup_ms, o->runs, o->run_ms);
      bool complete = true;
      for (int i = 0; i < pass.nwin; i++) complete &= pass.win_count[i] > 0;
      if (!complete) {
         gb_result_finish(&res, "fail", NULL, "one or more measured windows had no completions");
      } else {
         gb_result_stream_metrics(&res, &pass, NULL);
         struct gb_samples us = {0};
         gb_pass_rate(&pass, &us);
         cp_depth_derive(o, &res, &us);
         gb_samples_free(&us);
         gb_result_end_metrics(&res);
         struct gb_check chk = {0};
         cp_depth_check_z(st, 0.25f + 0.0625f * (float)((k - 1u) & 3u), &chk);
         gb_result_check(&res, &chk);
         gb_result_finish(&res, chk.valid ? "ok" : "fail", "us_per_submit",
                          chk.valid ? NULL : "depth readback mismatch");
      }
      gb_pass_free(&pass);
   }
   return 0;
}

/* ---- render.disjoint_att_barriers ---- */

@interface GBCpDisjointState : NSObject
@property(nonatomic) uint32_t w, h, passes;
@property(nonatomic) bool cdmFeed;
@property(nonatomic) uint64_t lastK;
@property(nonatomic, strong) NSArray<id<MTLTexture>> *rts;
@property(nonatomic, strong) id<MTLRenderPipelineState> rp;
@property(nonatomic, strong) id<MTLComputePipelineState> cpCdm;
@property(nonatomic, strong) id<MTLBuffer> feedBuf;
@end
@implementation GBCpDisjointState @end

static id
cp_disjoint_setup(const struct gb_opts *o, char *err, size_t n)
{
   const char *kind_s = gb_param(o, "kind", "disjoint");
   const char *res_s = gb_param(o, "res", "small");
   long passes = gb_param_int(o, "passes", 24);
   bool cdm_feed = false;
   if (!strcmp(kind_s, "disjoint")) cdm_feed = false;
   else if (!strcmp(kind_s, "cdm_feed")) cdm_feed = true;
   else if (!strcmp(kind_s, "disjoint_uab")) {
      snprintf(err, n, "Vulkan-only: UPDATE_AFTER_BIND descriptor set");
      return nil;
   } else {
      snprintf(err, n, "kind must be disjoint, disjoint_uab or cdm_feed");
      return nil;
   }
   uint32_t w = 0, h = 0;
   if (!parse_cp_res_mtl(res_s, &w, &h) || !strcmp(res_s, "t2") || !strcmp(res_s, "2048") || !strcmp(res_s, "1080p")) {
      snprintf(err, n, "bad res %s (small|half)", res_s);
      return nil;
   }
   if (passes < 4 || passes > 32) {
      snprintf(err, n, "passes must be 4..32");
      return nil;
   }
   GBCpDisjointState *st = [GBCpDisjointState new];
   st.w = w; st.h = h; st.passes = (uint32_t)passes; st.cdmFeed = cdm_feed;
   NSMutableArray<id<MTLTexture>> *rts = [NSMutableArray arrayWithCapacity:passes];
   for (uint32_t i = 0; i < st.passes; i++)
      [rts addObject:tex_ex_opt(w, h, MTLPixelFormatRGBA8Unorm, 1, MTLStorageModePrivate,
                                MTLTextureUsageRenderTarget, true)];
   st.rts = rts;
   if (cdm_feed) {
      st.feedBuf = buf_tracked(32u * 16u, false);
      st.cpCdm = cpipe("cp_disjoint_cdm_comp");
      st.rp = rpipe("fs_vert", "cp_disjoint_cdm_fs", false);
   } else {
      st.rp = rpipe("fs_vert", "color_frag", false);
   }
   return st;
}

static void
cp_disjoint_encode(id state, id<MTLCommandBuffer> cb, uint64_t k)
{
   GBCpDisjointState *st = state;
   st.lastK = k;
   uint32_t seed = (uint32_t)(k & 31u);
   for (uint32_t i = 0; i < st.passes; i++) {
      if (st.cdmFeed) {
         uint32_t cpc[2] = {i, seed};
         id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
         [ce setComputePipelineState:st.cpCdm];
         [ce setBuffer:st.feedBuf offset:0 atIndex:0];
         [ce setBytes:cpc length:sizeof(cpc) atIndex:1];
         [ce dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
         [ce endEncoding];
      }
      MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
      rpd.colorAttachments[0].texture = st.rts[i];
      rpd.colorAttachments[0].loadAction = MTLLoadActionDontCare;
      rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
      id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rpd];
      [re setRenderPipelineState:st.rp];
      if (st.cdmFeed) {
         [re setFragmentBuffer:st.feedBuf offset:0 atIndex:0];
         [re setFragmentBytes:&i length:sizeof(i) atIndex:1];
      } else {
         float col[4];
         gb_cp_disjoint_color(i, seed, 0, col);
         [re setFragmentBytes:col length:sizeof(col) atIndex:0];
      }
      [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
      [re endEncoding];
   }
}

static void
cp_disjoint_derive(const struct gb_opts *o, struct gb_result *r, const struct gb_samples *us)
{
   long passes = gb_param_int(o, "passes", 24);
   gb_derive_rate(r, "kpass_s", "kpass/s", us, (double)passes * 1e3);
   struct gb_samples per = {0};
   for (size_t i = 0; i < us->n; i++)
      gb_samples_push(&per, us->v[i] / (double)passes);
   gb_result_metric(r, "us_per_pass", "us", true, &per, false);
   gb_samples_free(&per);
}

static void
cp_disjoint_check(id state, struct gb_check *chk)
{
   GBCpDisjointState *st = state;
   uint32_t seed = (uint32_t)(st.lastK & 31u);
   uint8_t *got = malloc((size_t)st.w * st.h * 4u);
   uint32_t idxs[3] = {0u, st.passes / 2u, st.passes - 1u};
   chk->done = true;
   chk->valid = true;
   chk->crc = 0u;
   for (int ci = 0; ci < 3 && chk->valid; ci++) {
      uint32_t idx = idxs[ci];
      float expect[4];
      gb_cp_disjoint_color(idx, seed, st.cdmFeed ? 1 : 0, expect);
      mtl_tex_readback(st.rts[idx], got, st.w, st.h, 4u);
      struct gb_check one = {0};
      gb_cp_disjoint_check_rgba8(&one, got, st.w, st.h, expect, 2);
      chk->crc ^= one.crc;
      chk->valid = one.valid;
   }
   chk->expected = chk->crc;
   free(got);
}

static const char *const cp_disjoint_params[] = {"kind", "passes", "res", NULL};
static const struct mtest t_render_disjoint_att_barriers = {
   .name = "render.disjoint_att_barriers", .known = cp_disjoint_params, .depths = {1, 4}, .nd = 2,
   .setup = cp_disjoint_setup, .encode = cp_disjoint_encode, .derive = cp_disjoint_derive, .check = cp_disjoint_check,
};

/* ======================= table ======================= */

static int st_empty(const struct gb_opts *o) { return run_stream_test(o, &t_submit_empty); }
static int st_cl(const struct gb_opts *o) { return run_classic(o, &t_compute_light); }
static int st_ch(const struct gb_opts *o) { return run_classic(o, &t_compute_heavy); }
static int st_rl(const struct gb_opts *o) { return run_classic(o, &t_render_light); }
static int st_rh(const struct gb_opts *o) { return run_classic(o, &t_render_heavy); }
static int st_tvb(const struct gb_opts *o) { return run_classic(o, &t_render_tvb); }
static int st_copy(const struct gb_opts *o) { return run_classic(o, &t_copy_bw); }
static int st_diag_fill(const struct gb_opts *o) { return run_classic(o, &t_diag_fill); }
static int st_mem_buffer(const struct gb_opts *o) { return run_mem(o, false); }
static int st_mem_image(const struct gb_opts *o) { return run_mem(o, true); }
static int st_uber(const struct gb_opts *o) { return run_stream_test(o, &t_compute_uber); }
static int st_conv2d(const struct gb_opts *o) { return run_stream_test(o, &t_compute_conv2d); }
static int st_stereo(const struct gb_opts *o) { return run_stream_test(o, &t_compute_stereo); }
static int st_edge(const struct gb_opts *o) { return run_stream_test(o, &t_compute_edge); }
static int st_deferred(const struct gb_opts *o) { return run_stream_test(o, &t_render_deferred); }
static int st_mdi(const struct gb_opts *o) { return run_stream_test(o, &t_render_mdi); }
static int st_cmp(const struct gb_opts *o) { return run_stream_test(o, &t_compress_bw); }
static int st_shadow(const struct gb_opts *o) { return run_stream_test(o, &t_render_shadow); }
static int st_cull_mdi(const struct gb_opts *o) { return run_stream_test(o, &t_compute_cull_mdi); }
static int st_bubo(const struct gb_opts *o) { return run_stream_test(o, &t_render_bindless_ubo); }
static int st_fp16(const struct gb_opts *o) { return run_stream_test(o, &t_compute_fp16); }
static int st_xfer(const struct gb_opts *o) { return run_stream_test(o, &t_transfer_ops); }
static int st_postfx(const struct gb_opts *o) { return run_stream_test(o, &t_render_postfx); }
static int st_pass_chain(const struct gb_opts *o) { return run_stream_test(o, &t_render_pass_chain); }
static int st_tile_reduce(const struct gb_opts *o) { return run_stream_test(o, &t_compute_tile_reduce); }
static int st_small_dispatches(const struct gb_opts *o) { return run_stream_test(o, &t_compute_small_dispatches); }
static int st_volumetric_fog(const struct gb_opts *o) { return run_stream_test(o, &t_compute_volumetric_fog); }
static int st_tiled_lighting(const struct gb_opts *o) { return run_stream_test(o, &t_compute_tiled_lighting); }
static int st_gbuf_opaque(const struct gb_opts *o)
{
   if (o->mode == GB_MODE_QUEUES) {
      const int *depths = o->ndepths ? o->depths : t_render_gbuf_opaque.depths;
      int nd = o->ndepths ? o->ndepths : t_render_gbuf_opaque.nd;
      for (int i = 0; i < nd; i++)
         gb_result_simple(o, o->mode, depths[i], NULL, "skip", "mode=queues would share writable G-buffer");
      return 0;
   }
   return run_stream_test(o, &t_render_gbuf_opaque);
}
static int st_depth_clear_load(const struct gb_opts *o)
{
   if (!gb_check_params(o, cp_depth_params)) {
      gb_result_simple(o, o->mode, 1, NULL, "fail", "unknown param");
      return 0;
   }
   if (!strcmp(gb_param(o, "mode", "same_cb"), "multi_cb"))
      return run_depth_multi_cb_mtl(o);
   if (o->mode == GB_MODE_QUEUES) {
      const int *depths = o->ndepths ? o->depths : t_render_depth_clear_load.depths;
      int nd = o->ndepths ? o->ndepths : t_render_depth_clear_load.nd;
      for (int i = 0; i < nd; i++)
         gb_result_simple(o, o->mode, depths[i], NULL, "skip", "mode=queues would share writable depth targets");
      return 0;
   }
   return run_stream_test(o, &t_render_depth_clear_load);
}
static int st_disjoint_att_barriers(const struct gb_opts *o)
{
   if (o->mode == GB_MODE_QUEUES) {
      const int *depths = o->ndepths ? o->depths : t_render_disjoint_att_barriers.depths;
      int nd = o->ndepths ? o->ndepths : t_render_disjoint_att_barriers.nd;
      for (int i = 0; i < nd; i++)
         gb_result_simple(o, o->mode, depths[i], NULL, "skip", "mode=queues would share writable targets");
      return 0;
   }
   return run_stream_test(o, &t_render_disjoint_att_barriers);
}

static const struct {
   const char *name;
   int (*run)(const struct gb_opts *o);
} tests[] = {
   {"submit.empty", st_empty},
   {"compute.light", st_cl},
   {"compute.heavy", st_ch},
   {"render.light", st_rl},
   {"render.heavy", st_rh},
   {"render.tvb", st_tvb},
   {"sync.signal", run_sync},
   {"mem.buffer", st_mem_buffer},
   {"mem.image", st_mem_image},
   {"copy.bw", st_copy},
   {"diag.fill", st_diag_fill},
   {"concurrent.cr", run_concurrent},
   {"query", run_query},
   {"idle.wake", run_idle},
   /* 90%-coverage Wave-1 benchmarks */
   {"compute.uber", st_uber},
   {"compute.conv2d", st_conv2d},
   {"compute.stereo", st_stereo},
   {"compute.edge", st_edge},
   {"render.deferred", st_deferred},
   {"concurrent.sram", run_concurrent_sram},
   {"render.mdi", st_mdi},
   {"compile.pso", run_compile_pso},
   {"compress.bw", st_cmp},
   {"overlap.passes", run_overlap_passes},
   /* 90%-coverage Wave-2 heavy-game / AAA benchmarks */
   {"render.shadow", st_shadow},
   {"compute.cull_mdi", st_cull_mdi},
   {"render.bindless_ubo", st_bubo},
   {"compute.fp16", st_fp16},
   {"transfer.ops", st_xfer},
   {"render.postfx", st_postfx},
   {"render.pass_chain", st_pass_chain},
   /* game-derived benchmarks */
   {"compute.tile_reduce", st_tile_reduce},
   {"compute.small_dispatches", st_small_dispatches},
   {"compute.volumetric_fog", st_volumetric_fog},
   {"compute.tiled_lighting", st_tiled_lighting},
   {"render.gbuf_opaque", st_gbuf_opaque},
   {"render.depth_clear_load", st_depth_clear_load},
   {"render.disjoint_att_barriers", st_disjoint_att_barriers},
   {NULL, NULL},
};

int
main(int argc, char **argv)
{
   @autoreleasepool {
      if (argc == 3 && !strcmp(argv[1], "--dump-archive"))
         return dump_archives(argv[2]);
      struct gb_opts o;
      gb_parse_opts(&o, argc, argv);
      if (o.info)
         return print_info();
      if (o.list) {
         for (int i = 0; tests[i].name; i++)
            puts(tests[i].name);
         return 0;
      }
      if (!o.test)
         gb_die("need --test NAME, --list or --info (see --help)");
      for (int i = 0; tests[i].name; i++)
         if (!strcmp(tests[i].name, o.test))
            return tests[i].run(&o);
      gb_die("unknown test %s", o.test);
   }
}
