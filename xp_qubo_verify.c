#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <immintrin.h>
#include <omp.h>

#define D_DIM 64
#define CHUNK_SZ 16
#define PAGE_CHUNKS 16
#define PAGE_SZ 256

static inline double now_ms(void){ struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts); return ts.tv_sec*1000.0+ts.tv_nsec*1e-6; }
static inline uint64_t splitmix64(uint64_t *x){ uint64_t z=(*x+=0x9e3779b97f4a7c15ULL); z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL; z=(z^(z>>27))*0x94d049bb133111ebULL; return z^(z>>31); }
static inline float rand_uniform(uint64_t *s){ return (float)((splitmix64(s)>>40)*(1.0/16777216.0)); }
static inline float rand_normal(uint64_t *s){ float u1=rand_uniform(s); if(u1<1e-7f)u1=1e-7f; return sqrtf(-2.0f*logf(u1))*cosf(6.283185307f*rand_uniform(s)); }
static void *aligned_alloc64(size_t b){ void *p=NULL; if(posix_memalign(&p,64,b)!=0)return NULL; memset(p,0,b); return p; }
static inline int8_t clamp_i8(int v){ return v<-127?-127:(v>127?127:(int8_t)v); }

static inline float avx2_hsum_ps(__m256 v){
    __m128 lo=_mm256_castps256_ps128(v), hi=_mm256_extractf128_ps(v,1);
    lo=_mm_add_ps(lo,hi); __m128 shuf=_mm_movehdup_ps(lo), sums=_mm_add_ps(lo,shuf);
    shuf=_mm_movehl_ps(shuf,sums); return _mm_cvtss_f32(_mm_add_ss(sums,shuf));
}
static inline int32_t avx2_hsum_epi32(__m256i v){
    __m128i lo=_mm256_castsi256_si128(v), hi=_mm256_extracti128_si256(v,1);
    lo=_mm_add_epi32(lo,hi); lo=_mm_add_epi32(lo,_mm_shuffle_epi32(lo,_MM_SHUFFLE(1,0,3,2)));
    lo=_mm_add_epi32(lo,_mm_shuffle_epi32(lo,_MM_SHUFFLE(2,3,0,1))); return _mm_cvtsi128_si32(lo);
}
static inline float dot64_fp32(const float *a, const float *b){
    __m256 a0=_mm256_setzero_ps(), a1=_mm256_setzero_ps();
    for(int d=0;d<64;d+=16){
        a0=_mm256_fmadd_ps(_mm256_loadu_ps(a+d),_mm256_loadu_ps(b+d),a0);
        a1=_mm256_fmadd_ps(_mm256_loadu_ps(a+d+8),_mm256_loadu_ps(b+d+8),a1);
    }
    return avx2_hsum_ps(_mm256_add_ps(a0,a1));
}
static inline int32_t avx2_box_ub_dot(const __m256i q0,const __m256i q1,const __m256i q2,const __m256i q3,const __m256i n0,const __m256i n1,const int8_t *L,const int8_t *U){
    __m256i l0=_mm256_load_si256((const __m256i*)L), u0=_mm256_load_si256((const __m256i*)U), b0=_mm256_blendv_epi8(u0,l0,n0);
    __m256i l1=_mm256_load_si256((const __m256i*)(L+32)), u1=_mm256_load_si256((const __m256i*)(U+32)), b1=_mm256_blendv_epi8(u1,l1,n1);
    __m256i acc=_mm256_madd_epi16(q0,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(b0)));
    acc=_mm256_add_epi32(acc,_mm256_madd_epi16(q1,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(b0,1))));
    acc=_mm256_add_epi32(acc,_mm256_madd_epi16(q2,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(b1))));
    acc=_mm256_add_epi32(acc,_mm256_madd_epi16(q3,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(b1,1))));
    return avx2_hsum_epi32(acc);
}
static inline int32_t avx2_i8_dot(const __m256i q0,const __m256i q1,const __m256i q2,const __m256i q3,const int8_t *k){
    __m256i k0=_mm256_loadu_si256((const __m256i*)k), k1=_mm256_loadu_si256((const __m256i*)(k+32));
    __m256i acc=_mm256_madd_epi16(q0,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k0)));
    acc=_mm256_add_epi32(acc,_mm256_madd_epi16(q1,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k0,1))));
    acc=_mm256_add_epi32(acc,_mm256_madd_epi16(q2,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k1))));
    acc=_mm256_add_epi32(acc,_mm256_madd_epi16(q3,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k1,1))));
    return avx2_hsum_epi32(acc);
}
static inline __m128i avx2_i8_dot4(const __m256i q0,const __m256i q1,const __m256i q2,const __m256i q3,const int8_t *k){
    __m256i a0,a1,a2,a3;
    { __m256i k0=_mm256_load_si256((const __m256i*)(k)), k1=_mm256_load_si256((const __m256i*)(k+32));
      a0=_mm256_madd_epi16(q0,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k0)));
      a0=_mm256_add_epi32(a0,_mm256_madd_epi16(q1,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k0,1))));
      a0=_mm256_add_epi32(a0,_mm256_madd_epi16(q2,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k1))));
      a0=_mm256_add_epi32(a0,_mm256_madd_epi16(q3,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k1,1)))); }
    { __m256i k0=_mm256_load_si256((const __m256i*)(k+64)), k1=_mm256_load_si256((const __m256i*)(k+96));
      a1=_mm256_madd_epi16(q0,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k0)));
      a1=_mm256_add_epi32(a1,_mm256_madd_epi16(q1,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k0,1))));
      a1=_mm256_add_epi32(a1,_mm256_madd_epi16(q2,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k1))));
      a1=_mm256_add_epi32(a1,_mm256_madd_epi16(q3,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k1,1)))); }
    { __m256i k0=_mm256_load_si256((const __m256i*)(k+128)), k1=_mm256_load_si256((const __m256i*)(k+160));
      a2=_mm256_madd_epi16(q0,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k0)));
      a2=_mm256_add_epi32(a2,_mm256_madd_epi16(q1,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k0,1))));
      a2=_mm256_add_epi32(a2,_mm256_madd_epi16(q2,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k1))));
      a2=_mm256_add_epi32(a2,_mm256_madd_epi16(q3,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k1,1)))); }
    { __m256i k0=_mm256_load_si256((const __m256i*)(k+192)), k1=_mm256_load_si256((const __m256i*)(k+224));
      a3=_mm256_madd_epi16(q0,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k0)));
      a3=_mm256_add_epi32(a3,_mm256_madd_epi16(q1,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k0,1))));
      a3=_mm256_add_epi32(a3,_mm256_madd_epi16(q2,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k1))));
      a3=_mm256_add_epi32(a3,_mm256_madd_epi16(q3,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k1,1)))); }
    __m256i h01=_mm256_hadd_epi32(a0,a1), h23=_mm256_hadd_epi32(a2,a3), h=_mm256_hadd_epi32(h01,h23);
    return _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h,1));
}
static inline __m256 fast_exp256_ps(__m256 x){
    x=_mm256_max_ps(x,_mm256_set1_ps(-87.0f));
    const __m256 log2e=_mm256_set1_ps(1.44269504088896341f), c1=_mm256_set1_ps(0.693359375f), c2=_mm256_set1_ps(-2.12194440e-4f);
    __m256 fx=_mm256_round_ps(_mm256_mul_ps(x,log2e),_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC);
    x=_mm256_fnmadd_ps(fx,c2,_mm256_fnmadd_ps(fx,c1,x));
    __m256 y=_mm256_set1_ps(1.9875691500E-4f);
    y=_mm256_fmadd_ps(y,x,_mm256_set1_ps(1.3981999507E-3f));
    y=_mm256_fmadd_ps(y,x,_mm256_set1_ps(8.3334519073E-3f));
    y=_mm256_fmadd_ps(y,x,_mm256_set1_ps(4.1665795894E-2f));
    y=_mm256_fmadd_ps(y,x,_mm256_set1_ps(1.6666665459E-1f));
    y=_mm256_fmadd_ps(y,x,_mm256_set1_ps(5.0000001201E-1f));
    y=_mm256_fmadd_ps(y,_mm256_mul_ps(x,x),x);
    y=_mm256_add_ps(y,_mm256_set1_ps(1.0f));
    __m256i emm0=_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(fx),_mm256_set1_epi32(127)),23);
    return _mm256_mul_ps(y,_mm256_castsi256_ps(emm0));
}
static inline void avx2_accum_i8(float *acc,const int8_t *v,float sw_f){
    __m256 sw=_mm256_set1_ps(sw_f);
    for(int d=0;d<64;d+=16){
        __m128i vi=_mm_loadu_si128((const __m128i*)(v+d));
        _mm256_storeu_ps(acc+d,  _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vi)),sw,_mm256_loadu_ps(acc+d)));
        _mm256_storeu_ps(acc+d+8,_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(vi,8))),sw,_mm256_loadu_ps(acc+d+8)));
    }
}
static inline void avx2_scale_accum_i8(float *acc,float al_f,const int8_t *v,float sw_f){
    __m256 al=_mm256_set1_ps(al_f), sw=_mm256_set1_ps(sw_f);
    for(int d=0;d<64;d+=16){
        __m128i vi=_mm_loadu_si128((const __m128i*)(v+d));
        _mm256_storeu_ps(acc+d,  _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vi)),sw,_mm256_mul_ps(_mm256_loadu_ps(acc+d),al)));
        _mm256_storeu_ps(acc+d+8,_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(vi,8))),sw,_mm256_mul_ps(_mm256_loadu_ps(acc+d+8),al)));
    }
}

typedef struct { int16_t q_i16[D_DIM]; float qs, q_l2, q_l1_err; __m256i q0,q1,q2,q3,neg_lo,neg_hi; } PreparedQ;
static void prepare_q(const float *Q, PreparedQ *pq){
    float amax=1e-12f, n2=0; for(int d=0;d<D_DIM;d++){float a=fabsf(Q[d]); if(a>amax)amax=a; n2+=Q[d]*Q[d];}
    pq->q_l2=sqrtf(n2); float qs=amax/32767.0f, inv=32767.0f/amax, l1=0; int8_t nb[64];
    for(int d=0;d<D_DIM;d++){int v=(int)lrintf(Q[d]*inv); if(v>32767)v=32767; if(v<-32767)v=-32767; pq->q_i16[d]=(int16_t)v; nb[d]=(v<0)?-1:0; l1+=fabsf(Q[d]-v*qs);}
    pq->qs=qs; pq->q_l1_err=l1;
    pq->q0=_mm256_loadu_si256((const __m256i*)pq->q_i16); pq->q1=_mm256_loadu_si256((const __m256i*)(pq->q_i16+16));
    pq->q2=_mm256_loadu_si256((const __m256i*)(pq->q_i16+32)); pq->q3=_mm256_loadu_si256((const __m256i*)(pq->q_i16+48));
    pq->neg_lo=_mm256_loadu_si256((const __m256i*)nb); pq->neg_hi=_mm256_loadu_si256((const __m256i*)(nb+32));
}


#include <float.h>
#ifndef N_TOK
#define N_TOK (1u << 20)
#endif
#define N_PAGES (N_TOK / PAGE_SZ)
#define N_CHUNKS (N_TOK / CHUNK_SZ)
static void *xalloc64(size_t bytes){ size_t a=(bytes+63ULL)&~63ULL; void *p=aligned_alloc(64,a); if(!p){fprintf(stderr,"OOM\n");exit(1);} memset(p,0,a); return p; }

typedef struct {
    int8_t L_q[D_DIM];
    int8_t U_q[D_DIM];
    int8_t mu_q[D_DIM];
    float  s_mu;
    float  radius;
    float  pad[14];
} XPv4PageQ;

typedef struct {
    int8_t L_q[D_DIM];
    int8_t U_q[D_DIM];
    int8_t mu_q[D_DIM];
    float  s_mu;
    float  radius;
} __attribute__((aligned(64))) XPv4ChunkQ;

typedef struct { int u, v; float J; } Edge;

typedef struct {
    float q_f32[D_DIM];
    int16_t q_i16[D_DIM];
    int8_t  neg_mask[D_DIM];
    float q_s;
    float eps_Q1;
    float q_norm2;
    float E_out;
    float trivial_ub;
    uint32_t out_mask;
} QueryQ;

static inline int32_t dot_i16_i8_64(const int16_t *q, const int8_t *k){
    return avx2_i8_dot(_mm256_loadu_si256((const __m256i*)q), _mm256_loadu_si256((const __m256i*)(q+16)),
                       _mm256_loadu_si256((const __m256i*)(q+32)), _mm256_loadu_si256((const __m256i*)(q+48)), k);
}
static inline int32_t ub_box_dot_64(const int16_t *q, const int8_t *neg, const int8_t *L, const int8_t *U){
    __m256i q0=_mm256_loadu_si256((const __m256i*)q), q1=_mm256_loadu_si256((const __m256i*)(q+16));
    __m256i q2=_mm256_loadu_si256((const __m256i*)(q+32)), q3=_mm256_loadu_si256((const __m256i*)(q+48));
    __m256i n0=_mm256_loadu_si256((const __m256i*)neg), n1=_mm256_loadu_si256((const __m256i*)(neg+32));
    return avx2_box_ub_dot(q0,q1,q2,q3,n0,n1,L,U);
}

static inline float exact_dot_f32_i8_64(const float *Q, const int8_t *K) {
    __m256 acc = _mm256_setzero_ps();
    for (int d = 0; d < 64; d += 8) {
        __m256i k32 = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(K + d)));
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(k32), _mm256_loadu_ps(Q + d), acc);
    }
    __m128 s1 = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    __m128 s2 = _mm_hadd_ps(s1, s1);
    return _mm_cvtss_f32(_mm_hadd_ps(s2, s2));
}

static void prepare_query(QueryQ *qq) {
    float q_max = 0.0f, norm2_sq = 0.0f, l1 = 0.0f;
    for (int d = 0; d < D_DIM; d++) {
        float a = fabsf(qq->q_f32[d]);
        if (a > q_max) q_max = a;
        norm2_sq += qq->q_f32[d] * qq->q_f32[d];
        l1 += a;
    }
    qq->q_s = (q_max > 0.0f) ? (q_max / 32767.0f) * (1.0f + 1e-6f) : 1.0f;
    qq->q_norm2 = sqrtf(norm2_sq) * (1.0f + 1e-6f);
    qq->trivial_ub = l1 * (1.0f + 1e-6f);
    float eps = 0.0f;
    for (int d = 0; d < D_DIM; d++) {
        long v = lrintf(qq->q_f32[d] / qq->q_s);
        if (v > 32767) v = 32767;
        if (v < -32767) v = -32767;
        qq->q_i16[d] = (int16_t)v;
        qq->neg_mask[d] = (v < 0) ? (int8_t)-1 : (int8_t)0;
        eps += fabsf(qq->q_f32[d] - (float)v * qq->q_s);
    }
    qq->eps_Q1 = eps * (1.0f + 1e-6f);
}

static inline float eval_ub(const QueryQ *qq, const int8_t *L_q, const int8_t *U_q,
                            const int8_t *mu_q, float s_mu, float radius) {
    int32_t d_box = ub_box_dot_64(qq->q_i16, qq->neg_mask, L_q, U_q);
    float ub_box = (float)d_box * qq->q_s + qq->eps_Q1;
    int32_t d_mu = dot_i16_i8_64(qq->q_i16, mu_q);
    float ub_ball = (float)d_mu * (qq->q_s * s_mu) + 127.0f * qq->eps_Q1 * s_mu + qq->q_norm2 * radius;
    return (ub_box < ub_ball) ? ub_box : ub_ball;
}

static void build_qubo_index(int8_t *K_all, XPv4PageQ *pages, XPv4ChunkQ *chunks,
                             const Edge *in_edges, int n_in_edges) {
    #pragma omp parallel for schedule(static)
    for (uint32_t t = 0; t < N_TOK; t++) {
        int8_t *k = K_all + (size_t)t * D_DIM;
        for (int i = 0; i < 20; i++) k[i] = ((t >> i) & 1u) ? 1 : -1;
        for (int e = 0; e < n_in_edges; e++)
            k[20 + e] = (int8_t)(k[in_edges[e].u] * k[in_edges[e].v]);
    }
    #pragma omp parallel for schedule(static)
    for (uint32_t g = 0; g < N_CHUNKS; g++) {
        XPv4ChunkQ *ck = &chunks[g];
        float mean[D_DIM] = {0};
        for (int d = 0; d < D_DIM; d++) { ck->L_q[d] = 127; ck->U_q[d] = -127; }
        for (uint32_t i = 0; i < CHUNK_SZ; i++) {
            const int8_t *k = K_all + ((size_t)g * CHUNK_SZ + i) * D_DIM;
            for (int d = 0; d < D_DIM; d++) {
                if (k[d] < ck->L_q[d]) ck->L_q[d] = k[d];
                if (k[d] > ck->U_q[d]) ck->U_q[d] = k[d];
                mean[d] += (float)k[d];
            }
        }
        float max_m = 0.0f;
        for (int d = 0; d < D_DIM; d++) { mean[d] *= (1.0f / CHUNK_SZ); if (fabsf(mean[d]) > max_m) max_m = fabsf(mean[d]); }
        ck->s_mu = (max_m > 0.0f) ? (max_m / 127.0f) * (1.0f + 1e-6f) : 1.0f;
        for (int d = 0; d < D_DIM; d++) {
            long qm = lrintf(mean[d] / ck->s_mu);
            ck->mu_q[d] = (int8_t)(qm > 127 ? 127 : (qm < -127 ? -127 : qm));
        }
        float max_r2 = 0.0f;
        for (uint32_t i = 0; i < CHUNK_SZ; i++) {
            const int8_t *k = K_all + ((size_t)g * CHUNK_SZ + i) * D_DIM;
            float r2 = 0.0f;
            for (int d = 0; d < D_DIM; d++) { float diff = (float)k[d] - (float)ck->mu_q[d] * ck->s_mu; r2 += diff * diff; }
            if (r2 > max_r2) max_r2 = r2;
        }
        ck->radius = sqrtf(max_r2) * (1.0f + 1e-6f);
    }
    #pragma omp parallel for schedule(static)
    for (uint32_t p = 0; p < N_PAGES; p++) {
        XPv4PageQ *pg = &pages[p];
        float mean[D_DIM] = {0};
        for (int d = 0; d < D_DIM; d++) { pg->L_q[d] = 127; pg->U_q[d] = -127; }
        for (uint32_t i = 0; i < PAGE_SZ; i++) {
            const int8_t *k = K_all + ((size_t)p * PAGE_SZ + i) * D_DIM;
            for (int d = 0; d < D_DIM; d++) {
                if (k[d] < pg->L_q[d]) pg->L_q[d] = k[d];
                if (k[d] > pg->U_q[d]) pg->U_q[d] = k[d];
                mean[d] += (float)k[d];
            }
        }
        float max_m = 0.0f;
        for (int d = 0; d < D_DIM; d++) { mean[d] *= (1.0f / PAGE_SZ); if (fabsf(mean[d]) > max_m) max_m = fabsf(mean[d]); }
        pg->s_mu = (max_m > 0.0f) ? (max_m / 127.0f) * (1.0f + 1e-6f) : 1.0f;
        for (int d = 0; d < D_DIM; d++) {
            long qm = lrintf(mean[d] / pg->s_mu);
            pg->mu_q[d] = (int8_t)(qm > 127 ? 127 : (qm < -127 ? -127 : qm));
        }
        float max_r2 = 0.0f;
        for (uint32_t i = 0; i < PAGE_SZ; i++) {
            const int8_t *k = K_all + ((size_t)p * PAGE_SZ + i) * D_DIM;
            float r2 = 0.0f;
            for (int d = 0; d < D_DIM; d++) { float diff = (float)k[d] - (float)pg->mu_q[d] * pg->s_mu; r2 += diff * diff; }
            if (r2 > max_r2) max_r2 = r2;
        }
        pg->radius = sqrtf(max_r2) * (1.0f + 1e-6f);
    }
}

typedef struct { uint32_t o; float lb; } OuterOrder;
static int cmp_outer(const void *a, const void *b) {
    float la = ((const OuterOrder *)a)->lb, lb = ((const OuterOrder *)b)->lb;
    return (la < lb) ? -1 : (la > lb ? 1 : 0);
}

static void solve_qubo_hierarchical(
    int n_out_qubits, const float *h, const Edge *in_edges, int n_in_edges,
    const Edge *cross_edges, int n_cross, const Edge *out_edges, int n_out_edges,
    const int8_t *K_all, const XPv4PageQ *pages, const XPv4ChunkQ *chunks,
    float *out_best_E, uint64_t *out_best_state, uint64_t *out_chunks_opened, uint32_t *out_outer_pruned)
{
    uint32_t n_out_states = 1u << n_out_qubits;
    QueryQ *all_q = xalloc64((size_t)n_out_states * sizeof(QueryQ));
    OuterOrder *order = xalloc64((size_t)n_out_states * sizeof(OuterOrder));

    float best_E = FLT_MAX; uint64_t best_state = 0, total_chunks = 0; uint32_t outer_pruned = 0;

    #pragma omp parallel for schedule(static)
    for (uint32_t o = 0; o < n_out_states; o++) {
        QueryQ *qq = &all_q[o]; qq->out_mask = o;
        float E_out = 0.0f;
        for (int i = 0; i < 20; i++) qq->q_f32[i] = h[i];
        for (int e = 0; e < n_in_edges; e++) qq->q_f32[20 + e] = in_edges[e].J;
        for (int a = 0; a < n_out_qubits; a++) E_out -= h[20 + a] * (((o >> a) & 1u) ? 1.0f : -1.0f);
        for (int e = 0; e < n_out_edges; e++) {
            float su = ((o >> (out_edges[e].u - 20)) & 1u) ? 1.0f : -1.0f;
            float sv = ((o >> (out_edges[e].v - 20)) & 1u) ? 1.0f : -1.0f;
            E_out -= out_edges[e].J * su * sv;
        }
        for (int e = 0; e < n_cross; e++) {
            float so = ((o >> (cross_edges[e].v - 20)) & 1u) ? 1.0f : -1.0f;
            qq->q_f32[cross_edges[e].u] += cross_edges[e].J * so;
        }
        qq->E_out = E_out;
        prepare_query(qq);
        order[o].o = o; order[o].lb = E_out - qq->trivial_ub;
    }
    qsort(order, n_out_states, sizeof(OuterOrder), cmp_outer);

    uint32_t probe_n = (n_out_states < 32) ? n_out_states : 32;
    for (uint32_t idx = 0; idx < probe_n; idx++) {
        const QueryQ *qq = &all_q[order[idx].o];
        for (uint32_t p = 0; p < N_PAGES; p += 128) {
            uint32_t t = p * PAGE_SZ;
            float E = qq->E_out - exact_dot_f32_i8_64(qq->q_f32, K_all + (size_t)t * D_DIM);
            if (E < best_E) { best_E = E; best_state = ((uint64_t)qq->out_mask << 20) | t; }
        }
    }

    uint32_t idx = 0;
    while (idx < n_out_states) {
        uint32_t B = 0; uint32_t active_o_list[16];
        while (idx < n_out_states && B < 16) {
            uint32_t o = order[idx++].o;
            if (all_q[o].E_out - all_q[o].trivial_ub >= best_E) { outer_pruned++; continue; }
            active_o_list[B++] = o;
        }
        if (B == 0) break;
        QueryQ batch[16];
        for (uint32_t b = 0; b < B; b++) batch[b] = all_q[active_o_list[b]];

        #pragma omp parallel reduction(+:total_chunks)
        {
            float t_best_E = best_E; uint64_t t_best_state = best_state;
            #pragma omp for schedule(dynamic, 16)
            for (uint32_t p = 0; p < N_PAGES; p++) {
                const XPv4PageQ *pg = &pages[p];
                uint32_t active_mask = 0;
                for (uint32_t b = 0; b < B; b++) {
                    float ub = eval_ub(&batch[b], pg->L_q, pg->U_q, pg->mu_q, pg->s_mu, pg->radius);
                    if (ub > batch[b].E_out - t_best_E) active_mask |= (1u << b);
                }
                if (!active_mask) continue;
                for (uint32_t c_rel = 0; c_rel < 16; c_rel++) {
                    uint32_t g = p * 16 + c_rel;
                    const XPv4ChunkQ *ck = &chunks[g];
                    uint32_t m_ck = active_mask;
                    while (m_ck) {
                        int b = __builtin_ctz(m_ck); m_ck &= (m_ck - 1);
                        float ub_c = eval_ub(&batch[b], ck->L_q, ck->U_q, ck->mu_q, ck->s_mu, ck->radius);
                        if (ub_c <= batch[b].E_out - t_best_E) continue;
                        total_chunks++;
                        uint32_t base_t = g * CHUNK_SZ;
                        for (uint32_t i = 0; i < CHUNK_SZ; i++) {
                            float gain = exact_dot_f32_i8_64(batch[b].q_f32, K_all + (size_t)(base_t + i) * D_DIM);
                            float E = batch[b].E_out - gain;
                            if (E < t_best_E) { t_best_E = E; t_best_state = ((uint64_t)batch[b].out_mask << 20) | (base_t + i); }
                        }
                    }
                }
            }
            #pragma omp critical
            { if (t_best_E < best_E) { best_E = t_best_E; best_state = t_best_state; } }
        }
    }
    *out_best_E = best_E; *out_best_state = best_state;
    *out_chunks_opened = total_chunks; *out_outer_pruned = outer_pruned;
    free(all_q); free(order);
}

/* Independent path: no pruning, full 2^20 inner scan for every outer state. */
static void solve_qubo_fullscan(
    int n_out_qubits, const float *h, const Edge *in_edges, int n_in_edges,
    const Edge *cross_edges, int n_cross, const Edge *out_edges, int n_out_edges,
    const int8_t *K_all, float *out_best_E, uint64_t *out_best_state)
{
    uint32_t n_out_states = 1u << n_out_qubits;
    float best_E = FLT_MAX; uint64_t best_state = 0;

    #pragma omp parallel
    {
        int tid = omp_get_thread_num(), nthr = omp_get_num_threads();
        float t_best_E = FLT_MAX; uint64_t t_best_state = 0;
        for (uint32_t o = (uint32_t)tid; o < n_out_states; o += (uint32_t)nthr) {
            float q[D_DIM]; for (int d = 0; d < D_DIM; d++) q[d] = 0.0f;
            float E_out = 0.0f;
            for (int i = 0; i < 20; i++) q[i] = h[i];
            for (int e = 0; e < n_in_edges; e++) q[20 + e] = in_edges[e].J;
            for (int a = 0; a < n_out_qubits; a++) E_out -= h[20 + a] * (((o >> a) & 1u) ? 1.0f : -1.0f);
            for (int e = 0; e < n_out_edges; e++) {
                float su = ((o >> (out_edges[e].u - 20)) & 1u) ? 1.0f : -1.0f;
                float sv = ((o >> (out_edges[e].v - 20)) & 1u) ? 1.0f : -1.0f;
                E_out -= out_edges[e].J * su * sv;
            }
            for (int e = 0; e < n_cross; e++) {
                float so = ((o >> (cross_edges[e].v - 20)) & 1u) ? 1.0f : -1.0f;
                q[cross_edges[e].u] += cross_edges[e].J * so;
            }
            float mx = -FLT_MAX; uint32_t arg = 0;
            for (uint32_t t = 0; t < N_TOK; t++) {
                float g = exact_dot_f32_i8_64(q, K_all + (size_t)t * D_DIM);
                if (g > mx) { mx = g; arg = t; }
            }
            float E = E_out - mx;
            if (E < t_best_E) { t_best_E = E; t_best_state = ((uint64_t)o << 20) | arg; }
        }
        #pragma omp critical
        { if (t_best_E < best_E) { best_E = t_best_E; best_state = t_best_state; } }
    }
    *out_best_E = best_E; *out_best_state = best_state;
}

/* Independent optimality certificate for large K: exhaustive over outer states
   using only the provable trivial Holder bound |<q,k>| <= |q|_1 (spin keys),
   with an exact FP32 full inner scan for every outer state that could still
   beat the claimed optimum. Proves the returned energy is the global minimum. */
static int certify_optimality(
    int n_out_qubits, const float *h, const Edge *in_edges, int n_in_edges,
    const Edge *cross_edges, int n_cross, const Edge *out_edges, int n_out_edges,
    const int8_t *K_all, float claimed_E, uint32_t *out_scanned, double *out_ms)
{
    uint32_t n_out_states = 1u << n_out_qubits;
    double t0 = now_ms();
    float global_min = FLT_MAX; uint32_t scanned = 0;
    #pragma omp parallel for schedule(dynamic, 8) reduction(min:global_min) reduction(+:scanned)
    for (uint32_t o = 0; o < n_out_states; o++) {
        float q[D_DIM]; for (int d = 0; d < D_DIM; d++) q[d] = 0.0f;
        float E_out = 0.0f;
        for (int i = 0; i < 20; i++) q[i] = h[i];
        for (int e = 0; e < n_in_edges; e++) q[20 + e] = in_edges[e].J;
        for (int a = 0; a < n_out_qubits; a++) E_out -= h[20 + a] * (((o >> a) & 1u) ? 1.0f : -1.0f);
        for (int e = 0; e < n_out_edges; e++) {
            float su = ((o >> (out_edges[e].u - 20)) & 1u) ? 1.0f : -1.0f;
            float sv = ((o >> (out_edges[e].v - 20)) & 1u) ? 1.0f : -1.0f;
            E_out -= out_edges[e].J * su * sv;
        }
        for (int e = 0; e < n_cross; e++) {
            float so = ((o >> (cross_edges[e].v - 20)) & 1u) ? 1.0f : -1.0f;
            q[cross_edges[e].u] += cross_edges[e].J * so;
        }
        float l1 = 0.0f; for (int d = 0; d < D_DIM; d++) l1 += fabsf(q[d]);
        float lb_safe = E_out - l1 * (1.0f + 1e-5f) - 1e-5f;
        if (lb_safe > claimed_E) continue;   /* no inner state can exceed |q|_1 (with FP32 slack) */
        scanned++;
        float mx = -FLT_MAX;
        for (uint32_t t = 0; t < N_TOK; t++) {
            float g = exact_dot_f32_i8_64(q, K_all + (size_t)t * D_DIM);
            if (g > mx) mx = g;
        }
        float E = E_out - mx;
        if (E < global_min) global_min = E;
    }
    *out_scanned = scanned; *out_ms = now_ms() - t0;
    return (global_min <= claimed_E + 1e-4f && global_min >= claimed_E - 1e-4f) ? 1 : 0;
}

static uint32_t rng_state = 0x1337C0DEu;
static float randf_sym(void) {
    rng_state = rng_state * 1664525u + 1013904223u;
    return ((float)(rng_state >> 8) / 16777216.0f) * 2.0f - 1.0f;
}

int main(void) {
    int8_t *K_all = xalloc64((size_t)N_TOK * D_DIM);
    XPv4PageQ *pages = xalloc64((size_t)N_PAGES * sizeof(XPv4PageQ));
    XPv4ChunkQ *chunks = xalloc64((size_t)N_CHUNKS * sizeof(XPv4ChunkQ));

    float h[40];
    for (int i = 0; i < 32; i++) h[i] = randf_sym() * 1.5f;

    Edge in_edges[64], cross_edges[64], out_edges[64];
    int n_in = 40, n_cross = 32, n_out = 24;
    for (int e = 0; e < n_in; e++) {
        in_edges[e].u = e % 20; in_edges[e].v = (e * 7 + 3) % 20;
        if (in_edges[e].v == in_edges[e].u) in_edges[e].v = (in_edges[e].u + 1) % 20;
        in_edges[e].J = randf_sym() * 0.8f;
    }
    for (int e = 0; e < n_cross; e++) {
        cross_edges[e].u = (e * 5) % 20; cross_edges[e].v = 20 + (e % 12);
        cross_edges[e].J = randf_sym() * 0.5f;
    }
    for (int e = 0; e < n_out; e++) {
        out_edges[e].u = 20 + (e % 12); out_edges[e].v = 20 + ((e * 5 + 1) % 12);
        if (out_edges[e].v == out_edges[e].u) out_edges[e].v = 20 + ((out_edges[e].u - 20 + 1) % 12);
        out_edges[e].J = randf_sym() * 0.9f;
    }

    /* Extend the Hamiltonian to outer qubits 12..19 for the 36Q case. Everything
       above is generated first, so the 24Q/30Q/32Q instances are bit-identical. */
    for (int i = 32; i < 40; i++) h[i] = randf_sym() * 1.5f;
    for (int e = n_cross; e < n_cross + 16; e++) {
        cross_edges[e].u = (e * 3) % 20; cross_edges[e].v = 20 + (12 + (e % 8));
        cross_edges[e].J = randf_sym() * 0.5f;
    }
    n_cross += 16;
    for (int e = n_out; e < n_out + 16; e++) {
        out_edges[e].u = 20 + (12 + (e % 8)); out_edges[e].v = 20 + (12 + ((e * 3 + 1) % 8));
        if (out_edges[e].v == out_edges[e].u) out_edges[e].v = 20 + (12 + ((out_edges[e].u - 20 - 12 + 1) % 8));
        out_edges[e].J = randf_sym() * 0.9f;
    }
    n_out += 16;

    double t0 = now_ms();
    build_qubo_index(K_all, pages, chunks, in_edges, n_in);
    printf("Build XPv4 (2^20 base spins): %.2f ms\n", now_ms() - t0);

    float xp_E = 0.0f; uint64_t xp_s = 0, ck = 0; uint32_t op = 0;
    int Ks[5] = {4, 10, 12, 16, 20};
    int n_k = getenv("QUBO_40") ? 5 : 4;
    int all_ok = 1;
    for (int ki = 0; ki < n_k; ki++) {
        int Kq = Ks[ki];
        Edge cross_f[64], out_f[64]; int nc = 0, no = 0;
        for (int e = 0; e < n_cross; e++) if (cross_edges[e].v < 20 + Kq) cross_f[nc++] = cross_edges[e];
        for (int e = 0; e < n_out; e++) if (out_edges[e].u < 20 + Kq && out_edges[e].v < 20 + Kq) out_f[no++] = out_edges[e];

        double t1 = now_ms();
        solve_qubo_hierarchical(Kq, h, in_edges, n_in, cross_f, nc, out_f, no,
                                K_all, pages, chunks, &xp_E, &xp_s, &ck, &op);
        double dt_xp = now_ms() - t1;

        if (Kq >= 16) {
            uint32_t scanned = 0; double dt_cert = 0;
            int ok = certify_optimality(Kq, h, in_edges, n_in, cross_f, nc, out_f, no,
                                        K_all, xp_E, &scanned, &dt_cert);
            if (!ok) all_ok = 0;
            printf("[%2dQ / %.3fB states] B&B: %8.3f ms E=%.5f (0x%08llx) | CERT: %8.1f ms (%u/%u outer scanned) | %s\n",
                   20 + Kq, (double)(1ULL << (20 + Kq)) / 1e9, dt_xp, xp_E, (unsigned long long)xp_s,
                   dt_cert, scanned, 1u << Kq, ok ? "PROVEN OPTIMAL" : "MISMATCH");
            continue;
        }

        double t2 = now_ms();
        float fs_E = 0.0f; uint64_t fs_s = 0;
        solve_qubo_fullscan(Kq, h, in_edges, n_in, cross_f, nc, out_f, no, K_all, &fs_E, &fs_s);
        double dt_fs = now_ms() - t2;

        int ok = fabsf(xp_E - fs_E) < 1e-4f;
        if (!ok) all_ok = 0;
        printf("[%2dQ / %.3fB states] B&B: %8.3f ms E=%.5f (0x%08llx) | FULL SCAN: %9.1f ms E=%.5f (0x%08llx) | %s\n",
               20 + Kq, (double)(1ULL << (20 + Kq)) / 1e9, dt_xp, xp_E, (unsigned long long)xp_s,
               dt_fs, fs_E, (unsigned long long)fs_s, ok ? "MATCH" : "MISMATCH");
    }

    free(K_all); free(pages); free(chunks);
    return all_ok ? 0 : 1;
}
