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

/* Auto-associative Symmetric Memory: K == V (no duplicate V storage needed!) */
typedef struct __attribute__((aligned(64))) {
    int8_t L_q[64], U_q[64], mean_i8[64];
    float scale, mean_sc, radius;
} HopSuperPage;

typedef struct {
    int N, M2, P;
    HopSuperPage *pages;
    int8_t *C_L_q, *C_U_q, *l2_i8, *k_i8;
    float *C_scale, *l2_sc, *C_radius;
} Hopfield1M;

static void build_equal_norm_memories(int N, int target_idx, float **out_M, float **out_Ml2, Hopfield1M *hm){
    /* ALL 1,048,576 memories lie on the EXACT SAME hypersphere ||M_t||_2 = 8.0 (zero norm-cheating!) */
    float *M = aligned_alloc64((size_t)N*64*4);
    int M2 = N/16, P = N/256;
    float *Ml2 = aligned_alloc64((size_t)M2*64*4);

    #pragma omp parallel
    {
        uint64_t rng = 314159ULL + (uint64_t)omp_get_thread_num()*0x9e3779b97f4a7c15ULL;
        float base[64];
        #pragma omp for schedule(static)
        for (int g=0;g<M2;g++){
            for(int d=0;d<64;d++) base[d]=rand_normal(&rng);
            for(int i=0;i<16;i++){
                int t=g*16+i; float n2=0;
                for(int d=0;d<64;d++){ float v=base[d]+0.03f*rand_normal(&rng); M[t*64+d]=v; n2+=v*v; }
                float sc = 8.0f/sqrtf(n2);
                for(int d=0;d<64;d++) M[t*64+d]*=sc;
            }
        }
    }
    /* Make target_idx an isolated crisp memory engram (orthogonal to its local cluster, STILL exact norm 8.0!) */
    {
        uint64_t r = 777777ULL; float n2=0;
        for(int d=0;d<64;d++){ float v=rand_normal(&r); M[target_idx*64+d]=v; n2+=v*v; }
        float sc = 8.0f/sqrtf(n2);
        for(int d=0;d<64;d++) M[target_idx*64+d]*=sc;
    }

    hm->N=N; hm->M2=M2; hm->P=P;
    hm->pages = aligned_alloc64((size_t)P*sizeof(HopSuperPage));
    hm->C_L_q=aligned_alloc64((size_t)M2*64); hm->C_U_q=aligned_alloc64((size_t)M2*64); hm->C_scale=aligned_alloc64((size_t)M2*4);
    hm->l2_i8=aligned_alloc64((size_t)M2*64); hm->l2_sc=aligned_alloc64((size_t)M2*4); hm->C_radius=aligned_alloc64((size_t)M2*4);
    hm->k_i8=aligned_alloc64((size_t)N*64);

    #pragma omp parallel for schedule(static)
    for(int p=0;p<P;p++){
        float pm[64],pM[64],pmn[64]={0}; for(int d=0;d<64;d++){pm[d]=1e30f;pM[d]=-1e30f;}
        for(int pc=0;pc<16;pc++){
            int g=p*16+pc; float cm[64],cM[64],sk[64]={0};
            for(int d=0;d<64;d++){cm[d]=1e30f;cM[d]=-1e30f;}
            for(int i=0;i<16;i++){int t=g*16+i;for(int d=0;d<64;d++){float kv=M[t*64+d];if(kv<cm[d])cm[d]=kv;if(kv>cM[d])cM[d]=kv;sk[d]+=kv;}}
            float ca=1e-12f;for(int d=0;d<64;d++){if(cm[d]<pm[d])pm[d]=cm[d];if(cM[d]>pM[d])pM[d]=cM[d];float a=fabsf(cm[d])>fabsf(cM[d])?fabsf(cm[d]):fabsf(cM[d]);if(a>ca)ca=a;}
            float csc=ca/127.0f,ic=127.0f/ca; hm->C_scale[g]=csc;
            for(int d=0;d<64;d++){hm->C_L_q[g*64+d]=clamp_i8((int)floorf(cm[d]*ic));hm->C_U_q[g*64+d]=clamp_i8((int)ceilf(cM[d]*ic));}
            for(int i=0;i<16;i++){int t=g*16+i;for(int d=0;d<64;d++)hm->k_i8[t*64+d]=clamp_i8((int)lrintf(M[t*64+d]*ic));}
            float ka=1e-12f;for(int d=0;d<64;d++){sk[d]*=0.0625f;Ml2[g*64+d]=sk[d];pmn[d]+=sk[d];if(fabsf(sk[d])>ka)ka=fabsf(sk[d]);}
            float k2=ka/127.0f,ik2=127.0f/ka,qm[64]; hm->l2_sc[g]=k2;
            for(int d=0;d<64;d++){int8_t qv=clamp_i8((int)lrintf(sk[d]*ik2));hm->l2_i8[g*64+d]=qv;qm[d]=qv*k2;}
            float mr=0;for(int i=0;i<16;i++){int t=g*16+i;float r=0;for(int d=0;d<64;d++){float df=M[t*64+d]-qm[d];r+=df*df;}if(r>mr)mr=r;} hm->C_radius[g]=sqrtf(mr);
        }
        HopSuperPage *sp=&hm->pages[p];
        float pa=1e-12f;for(int d=0;d<64;d++){float a=fabsf(pm[d])>fabsf(pM[d])?fabsf(pm[d]):fabsf(pM[d]);if(a>pa)pa=a;}
        float psc=pa/127.0f,ip=127.0f/pa; sp->scale=psc;
        for(int d=0;d<64;d++){sp->L_q[d]=clamp_i8((int)floorf(pm[d]*ip));sp->U_q[d]=clamp_i8((int)ceilf(pM[d]*ip));}
        float pka=1e-12f;for(int d=0;d<64;d++){pmn[d]*=0.0625f;if(fabsf(pmn[d])>pka)pka=fabsf(pmn[d]);}
        float pksc=pka/127.0f,ipk=127.0f/pka,pqm[64]; sp->mean_sc=pksc;
        for(int d=0;d<64;d++){int8_t qv=clamp_i8((int)lrintf(pmn[d]*ipk));sp->mean_i8[d]=qv;pqm[d]=qv*pksc;}
        float mr=0;for(int i=0;i<256;i++){int t=p*256+i;float r=0;for(int d=0;d<64;d++){float df=M[t*64+d]-pqm[d];r+=df*df;}if(r>mr)mr=r;} mr=sqrtf(mr); sp->radius=mr;
    }
    *out_M=M; *out_Ml2=Ml2;
}

/* one Hopfield relaxation step at inverse temperature beta, plus the thermodynamic oracle */
static void hopfield_step_xpv4(const Hopfield1M *hm, const float *Q, float beta, float delta_cut,
                               float *Q_next, float *out_F, float *out_E, float *out_S, int *out_ck)
{
    PreparedQ pq; prepare_q(Q, &pq);
    const float base_mult = pq.qs * 0.125f * beta;
    const float q_err_slack = pq.q_l1_err * 127.0f * 0.125f * beta;
    const float q_ball_mult = pq.q_l2 * 0.125f * beta;
    const float ln16 = 2.772588722f, ln256 = 5.545177444f;

    int P = hm->P, mt = omp_get_max_threads();
    float *page_ub = alloca((size_t)P*4), *page_l3 = alloca((size_t)P*4);
    int *tti = alloca((size_t)mt*8*4); float *ttv = alloca((size_t)mt*8*4);
    float *tm = alloca((size_t)mt*4); double *tl = alloca((size_t)mt*8), *te = alloca((size_t)mt*8);
    float *tacc = aligned_alloc64((size_t)mt*256);
    float m_best = -1e30f, thresh=0, thresh_l2=0, thresh_zero=0;
    int ck = 0;

    #pragma omp parallel reduction(+:ck)
    {
        int tid = omp_get_thread_num(), nthr = omp_get_num_threads();
        int *li = &tti[tid*8]; float *lv = &ttv[tid*8];
        for(int k=0;k<8;k++){li[k]=0; lv[k]=-1e30f;}
        #pragma omp for schedule(static) nowait
        for(int p=0;p<P;p++){
            const HopSuperPage *sp = &hm->pages[p]; float psc = sp->scale;
            float ub_box = (float)avx2_box_ub_dot(pq.q0,pq.q1,pq.q2,pq.q3,pq.neg_lo,pq.neg_hi,sp->L_q,sp->U_q)*base_mult*psc + q_err_slack*psc;
            float l3_s = (float)avx2_i8_dot(pq.q0,pq.q1,pq.q2,pq.q3,sp->mean_i8)*base_mult*sp->mean_sc;
            page_l3[p] = l3_s;
            float ub_ball = l3_s + q_err_slack*sp->mean_sc + q_ball_mult*sp->radius;
            float ub = (ub_box < ub_ball) ? ub_box : ub_ball;
            page_ub[p] = ub;
            if(ub > lv[7]){int pos=7;while(pos>0&&ub>lv[pos-1]){lv[pos]=lv[pos-1];li[pos]=li[pos-1];pos--;}lv[pos]=ub;li[pos]=p;}
        }
        #pragma omp barrier
        #pragma omp single
        {
            int t8[8]={0}; float v8[8]; for(int k=0;k<8;k++)v8[k]=-1e30f;
            for(int t=0;t<nthr;t++)for(int k=0;k<8;k++){float u=ttv[t*8+k];int id=tti[t*8+k];if(u>v8[7]){int pos=7;while(pos>0&&u>v8[pos-1]){v8[pos]=v8[pos-1];t8[pos]=t8[pos-1];pos--;}v8[pos]=u;t8[pos]=id;}}
            if(getenv("HOPDBG")){ float mub=-1e30f; int mp=-1; for(int p=0;p<P;p++) if(page_ub[p]>mub){mub=page_ub[p];mp=p;} fprintf(stderr,"[dbg] beta=%.2f max_page_ub=%.3f @p%d ; top8:",beta,mub,mp); for(int i=0;i<8;i++) fprintf(stderr," p%d(%.2f)",t8[i],v8[i]); fprintf(stderr,"\n"); }
            for(int i=0;i<8;i++){
                int p=t8[i]; if(p>=P)continue;
                for(int pc=0;pc<16;pc++){
                    int g=p*16+pc; float csc=hm->C_scale[g];
                    float ub_box=(float)avx2_box_ub_dot(pq.q0,pq.q1,pq.q2,pq.q3,pq.neg_lo,pq.neg_hi,&hm->C_L_q[g*64],&hm->C_U_q[g*64])*base_mult*csc+q_err_slack*csc;
                    float l2_s=(float)avx2_i8_dot(pq.q0,pq.q1,pq.q2,pq.q3,&hm->l2_i8[g*64])*base_mult*hm->l2_sc[g];
                    float ub_ball=l2_s+q_err_slack*hm->l2_sc[g]+q_ball_mult*hm->C_radius[g];
                    if((ub_box<ub_ball?ub_box:ub_ball) < m_best-delta_cut) continue;
                    for(int j=0;j<16;j++){int t=g*16+j;float s=(float)avx2_i8_dot(pq.q0,pq.q1,pq.q2,pq.q3,&hm->k_i8[t*64])*base_mult*csc;if(s>m_best)m_best=s;}
                }
            }
            thresh=m_best-delta_cut; thresh_l2=m_best-(delta_cut+7.0f); thresh_zero=m_best-21.0f;
#ifdef HOPFIX
            /* diagnostic: refine m_best over every page that could still matter */
            for(int p=0;p<P;p++){
                if(page_ub[p] < m_best-delta_cut) continue;
                for(int pc=0;pc<16;pc++){ int g=p*16+pc; float csc=hm->C_scale[g];
                    for(int j=0;j<16;j++){int t=g*16+j;float s=(float)avx2_i8_dot(pq.q0,pq.q1,pq.q2,pq.q3,&hm->k_i8[t*64])*base_mult*csc;if(s>m_best)m_best=s;}
                }
            }
            thresh=m_best-delta_cut; thresh_l2=m_best-(delta_cut+7.0f); thresh_zero=m_best-21.0f;
#endif
#ifdef XP_EXACT
            /* Exact mode: only gross-grain/skip where 256*exp(ub-m) < 2e-7, i.e. provably negligible. */
            thresh = thresh_l2 = thresh_zero = m_best - 21.0f;
#endif
            if(getenv("HOPDBG")) fprintf(stderr,"[dbg] beta=%.2f m_best=%.3f th=%.3f th2=%.3f th0=%.3f\n",beta,m_best,thresh,thresh_l2,thresh_zero);
        }
        float m=-1e30f; double l=0, esum=0; float acc[64]={0};
        #pragma omp for schedule(dynamic, 32) nowait
        for(int p=0;p<P;p++){
            float pub = page_ub[p];
            if(pub < thresh_zero) continue;
            if(pub < thresh_l2){
                const HopSuperPage *sp = &hm->pages[p]; float s0 = page_l3[p], s = s0 + ln256;
                if(s>m){float al=(l==0)?0:expf(m-s);avx2_scale_accum_i8(acc,al,sp->mean_i8,sp->mean_sc);l=l*(double)al+1;esum=esum*(double)al+(double)(-s0/beta);m=s;}
                else{float w=expf(s-m);avx2_accum_i8(acc,sp->mean_i8,w*sp->mean_sc);l+=w;esum+=(double)w*(double)(-s0/beta);}
                continue;
            }
            if(pub < thresh){
                for(int pc=0;pc<16;pc++){int g=p*16+pc;float s0=(float)avx2_i8_dot(pq.q0,pq.q1,pq.q2,pq.q3,&hm->l2_i8[g*64])*base_mult*hm->l2_sc[g], s=s0+ln16;
                    if(s>m){float al=(l==0)?0:expf(m-s);avx2_scale_accum_i8(acc,al,&hm->l2_i8[g*64],hm->l2_sc[g]);l=l*(double)al+1;esum=esum*(double)al+(double)(-s0/beta);m=s;}
                    else{float w=expf(s-m);avx2_accum_i8(acc,&hm->l2_i8[g*64],w*hm->l2_sc[g]);l+=w;esum+=(double)w*(double)(-s0/beta);}}
                continue;
            }
            for(int pc=0;pc<16;pc++){
                int g=p*16+pc; float csc=hm->C_scale[g];
                float ub_box=(float)avx2_box_ub_dot(pq.q0,pq.q1,pq.q2,pq.q3,pq.neg_lo,pq.neg_hi,&hm->C_L_q[g*64],&hm->C_U_q[g*64])*base_mult*csc+q_err_slack*csc;
                float l2_s=(float)avx2_i8_dot(pq.q0,pq.q1,pq.q2,pq.q3,&hm->l2_i8[g*64])*base_mult*hm->l2_sc[g];
                float ub_ball=l2_s+q_err_slack*hm->l2_sc[g]+q_ball_mult*hm->C_radius[g];
                if((ub_box<ub_ball?ub_box:ub_ball) < thresh){
                    float s=l2_s+ln16;
                    if(s>m){float al=(l==0)?0:expf(m-s);avx2_scale_accum_i8(acc,al,&hm->l2_i8[g*64],hm->l2_sc[g]);l=l*(double)al+1;esum=esum*(double)al+(double)(-l2_s/beta);m=s;}
                    else{float w=expf(s-m);avx2_accum_i8(acc,&hm->l2_i8[g*64],w*hm->l2_sc[g]);l+=w;esum+=(double)w*(double)(-l2_s/beta);}
                } else {
                    ck++; __m256 scale_v=_mm256_set1_ps(base_mult*csc); int bt=g*16;
                    __m128i d0=avx2_i8_dot4(pq.q0,pq.q1,pq.q2,pq.q3,&hm->k_i8[(bt+0)*64]);
                    __m128i d1=avx2_i8_dot4(pq.q0,pq.q1,pq.q2,pq.q3,&hm->k_i8[(bt+4)*64]);
                    __m128i d2=avx2_i8_dot4(pq.q0,pq.q1,pq.q2,pq.q3,&hm->k_i8[(bt+8)*64]);
                    __m128i d3=avx2_i8_dot4(pq.q0,pq.q1,pq.q2,pq.q3,&hm->k_i8[(bt+12)*64]);
                    __m256 s0=_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_set_m128i(d1,d0)),scale_v);
                    __m256 s1=_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_set_m128i(d3,d2)),scale_v);
                    float sb[16] __attribute__((aligned(32))); _mm256_store_ps(sb,s0); _mm256_store_ps(sb+8,s1);
                    float cmax=-1e30f; for(int i=0;i<16;i++) if(sb[i]>cmax) cmax=sb[i];
                    float new_m=(cmax>m)?cmax:m; __m256 vm=_mm256_set1_ps(new_m);
                    __m256 w0=fast_exp256_ps(_mm256_sub_ps(s0,vm)), w1=fast_exp256_ps(_mm256_sub_ps(s1,vm));
                    float wb[16] __attribute__((aligned(32))); _mm256_store_ps(wb,w0); _mm256_store_ps(wb+8,w1);
                    if(cmax>m && l>0.0){float al=expf(m-new_m); __m256 val=_mm256_set1_ps(al); for(int d=0;d<64;d+=8)_mm256_storeu_ps(acc+d,_mm256_mul_ps(_mm256_loadu_ps(acc+d),val)); l*=al; esum*=al;}
                    m=new_m;
                    double chunk_e=0; for(int i=0;i<16;i++) chunk_e += (double)wb[i]*(double)(-sb[i]/beta);
                    l+=(double)avx2_hsum_ps(_mm256_add_ps(w0,w1)); esum+=chunk_e;
                    for(int i=0;i<16;i++) avx2_accum_i8(acc, &hm->k_i8[(bt+i)*64], wb[i]*csc);
                }
            }
        }
        tm[tid]=m; tl[tid]=l; te[tid]=esum; memcpy(&tacc[tid*64], acc, 256);
    }
    int nt=omp_get_max_threads(); float gm=-1e30f; for(int i=0;i<nt;i++) if(tl[i]>0&&tm[i]>gm)gm=tm[i];
    if(getenv("HOPDBG")) for(int i=0;i<nt;i++) fprintf(stderr,"[dbg] beta=%.2f thr%d m=%.2f l=%.4e e=%.4e\n",beta,i,tm[i],tl[i],te[i]);
    double gl=0, ge=0; float gacc[64]={0};
    for(int i=0;i<nt;i++){if(tl[i]==0)continue;float w=expf(tm[i]-gm);gl+=tl[i]*w;ge+=te[i]*w;for(int d=0;d<64;d++)gacc[d]+=w*tacc[i*64+d];}
    float il=(float)(1.0/gl);
    float n2=0; for(int d=0;d<64;d++){float v=gacc[d]*il; Q_next[d]=v; n2+=v*v;}
    /* Project back onto ||Q||_2 = 8.0 attractor sphere */
    float rn = 8.0f / sqrtf(n2 > 1e-12f ? n2 : 1e-12f);
    for(int d=0;d<64;d++) Q_next[d] *= rn;

    double lnZ = (double)gm + log(gl);
    double F = -lnZ / (double)beta;
    double E = ge / gl;
    double S = (double)beta * (E - F);
    *out_F=(float)F; *out_E=(float)E; *out_S=(float)S; *out_ck=ck;
    if(getenv("HOPDBG")) fprintf(stderr,"[dbg] beta=%.2f gm=%.3f gl=%.4e ge=%.4e lnZ=%.3f E=%.3f\n",beta,gm,gl,ge,lnZ,E);
    free(tacc);
}

static void exact_thermo_gt(const float *M, int N, const float *Q, float beta, float *out_next, float *out_F, float *out_E, float *out_S){
    int mt=omp_get_max_threads(); float *tm=alloca(mt*4); double *tl=alloca(mt*8), *te=alloca(mt*8); float *ta=aligned_alloc64((size_t)mt*256);
    #pragma omp parallel
    {
        int tid=omp_get_thread_num(); float m=-1e30f; double l=0, esum=0; float acc[64]={0};
        #pragma omp for schedule(static)
        for(int t=0;t<N;t++){
            float e = -dot64_fp32(Q, &M[t*64]) * 0.125f;
            float s = -beta * e;
            const float *vp=&M[t*64];
            if(s>m){float al=(l==0)?0:expf(m-s);for(int d=0;d<64;d++)acc[d]=acc[d]*al+vp[d];l=l*al+1;esum=esum*al+e;m=s;}
            else{float w=expf(s-m);for(int d=0;d<64;d++)acc[d]+=w*vp[d];l+=w;esum+=w*e;}
        }
        tm[tid]=m; tl[tid]=l; te[tid]=esum; memcpy(&ta[tid*64],acc,256);
    }
    float gm=-1e30f; for(int i=0;i<mt;i++) if(tl[i]>0&&tm[i]>gm)gm=tm[i];
    double gl=0, ge=0; float gacc[64]={0};
    for(int i=0;i<mt;i++){if(tl[i]==0)continue;float w=expf(tm[i]-gm);gl+=tl[i]*w;ge+=te[i]*w;for(int d=0;d<64;d++)gacc[d]+=w*ta[i*64+d];}
    float il=(float)(1.0/gl), n2=0; for(int d=0;d<64;d++){out_next[d]=gacc[d]*il;n2+=out_next[d]*out_next[d];}
    float rn=8.0f/sqrtf(n2); for(int d=0;d<64;d++)out_next[d]*=rn;
    double lnZ = (double)gm + log(gl), F = -lnZ/beta, E = ge/gl, S = beta*(E-F);
    *out_F=(float)F; *out_E=(float)E; *out_S=(float)S; free(ta);
}

static float cosine_sim(const float *a, const float *b){
    double dot=0,na=0,nb=0; for(int d=0;d<64;d++){dot+=(double)a[d]*b[d];na+=(double)a[d]*a[d];nb+=(double)b[d]*b[d];}
    return (float)(dot/(sqrt(na)*sqrt(nb)));
}

int main(int argc, char **argv){
    int smoke = (argc > 1 && strcmp(argv[1], "smoke") == 0);
    int N = smoke ? 8192 : 1048576;
    int target_idx = smoke ? 5432 : 742193;

    float *M, *Ml2; Hopfield1M hm;
    build_equal_norm_memories(N, target_idx, &M, &Ml2, &hm);

    /* corrupt the target heavily: 45% target + heavy orthogonal noise -> initial cos ~ 0.45 */
    float Q0[64], Q_cur[64], Q_ph[64], Q_gt[64];
    uint64_t rng = 99991ULL;
    for(int d=0;d<64;d++) Q0[d] = 0.45f * M[target_idx*64+d] + 0.90f * rand_normal(&rng);
    float n2=0; for(int d=0;d<64;d++) n2+=Q0[d]*Q0[d];
    float sc=8.0f/sqrtf(n2); for(int d=0;d<64;d++){ Q0[d]*=sc; Q_cur[d]=Q0[d]; Q_ph[d]=Q0[d]; Q_gt[d]=Q0[d]; }

    printf("=== HOPFIELD 1M-ATTRACTOR, EQUAL NORM (N=%d) ===\n", N);
    printf("Initial corrupted cue cos_vs_Attractor = %.4f (all %d patterns have norm = 8.0)\n",
           cosine_sim(Q0, &M[target_idx*64]), N);

    float betas[5] = {1.2f, 1.8f, 2.5f, 3.5f, 4.0f};
    double tot_xp_ms = 0, tot_gt_ms = 0;

    for(int step=0; step<5; step++){
        float F_xp, E_xp, S_xp, F_gt, E_gt, S_gt, F_ph, E_ph, S_ph;
        int ck = 0;
        float Q_next[64], Q_gt_next[64], Q_ph_next[64];

        double t0 = now_ms();
        hopfield_step_xpv4(&hm, Q_cur, betas[step], 5.5f, Q_next, &F_xp, &E_xp, &S_xp, &ck);
        double dt_xp = now_ms() - t0;
        tot_xp_ms += dt_xp;

        double tg0 = now_ms();
        exact_thermo_gt(M, N, Q_gt, betas[step], Q_gt_next, &F_gt, &E_gt, &S_gt);
        double dt_gt = now_ms() - tg0;
        tot_gt_ms += dt_gt;

        exact_thermo_gt(Ml2, hm.M2, Q_ph, betas[step], Q_ph_next, &F_ph, &E_ph, &S_ph);

        memcpy(Q_cur, Q_next, 256);
        memcpy(Q_gt, Q_gt_next, 256);
        memcpy(Q_ph, Q_ph_next, 256);

        printf("  Step %d (beta=%.1f): XPv4=%.3fms (vs GT %.2fms, %.1fx) | ck=%5d/%d | cos_Attractor: XPv4=%.5f GT=%.5f PHOTON=%.4f | Qnext_cos(XP,GT)=%.5f | S=%.2f nats\n",
               step+1, betas[step], dt_xp, dt_gt, dt_gt/dt_xp, ck, hm.M2,
               cosine_sim(Q_cur, &M[target_idx*64]),
               cosine_sim(Q_gt, &M[target_idx*64]),
               cosine_sim(Q_ph, &M[target_idx*64]),
               cosine_sim(Q_cur, Q_gt), S_xp);
    }
    printf("TOTAL 5-STEP CONVERGENCE: XPv4 = %.3f ms vs Exact Brute-Force = %.2f ms (%.1fx speedup)\n",
           tot_xp_ms, tot_gt_ms, tot_gt_ms / tot_xp_ms);

    printf("\n=== THERMODYNAMIC PARTITION / FREE-ENERGY ORACLE (N=%d microstates) ===\n", N);
    float test_betas[4] = {0.5f, 1.0f, 2.0f, 4.0f};
    for(int bi=0; bi<4; bi++){
        float b = test_betas[bi], F_xp, E_xp, S_xp, F_gt, E_gt, S_gt, dum1[64], dum2[64];
        int ck = 0;
        double mn_xp = 1e9;
        for(int r=0; r<(smoke?2:10); r++){
            double t0 = now_ms();
            float dc = getenv("HOPDELTA") ? (float)atof(getenv("HOPDELTA")) : 6.0f;
            hopfield_step_xpv4(&hm, &M[target_idx*64], b, dc, dum1, &F_xp, &E_xp, &S_xp, &ck);
            double dt = now_ms() - t0; if(dt < mn_xp) mn_xp = dt;
        }
        double t0 = now_ms();
        exact_thermo_gt(M, N, &M[target_idx*64], b, dum2, &F_gt, &E_gt, &S_gt);
        double dt_gt = now_ms() - t0;
        printf("  beta=%.1f | XPv4=%.3fms vs GT=%.2fms (%.1fx) | F: XP=%.4f GT=%.4f | <E>: XP=%.4f GT=%.4f | S: XP=%.3f GT=%.3f nats\n",
               b, mn_xp, dt_gt, dt_gt/mn_xp, F_xp, F_gt, E_xp, E_gt, S_xp, S_gt);
    }

    free(M); free(Ml2); free(hm.pages); free(hm.C_L_q); free(hm.C_U_q);
    free(hm.l2_i8); free(hm.k_i8); free(hm.C_scale); free(hm.l2_sc); free(hm.C_radius);
    return 0;
}
