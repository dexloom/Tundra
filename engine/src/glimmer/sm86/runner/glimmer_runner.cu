#include "glimmer/kernels/attn_int8.cuh"
#include "glimmer/target/target_engine.hpp"
#include "glimmer/draft/proposal.hpp"
#include "glimmer/tp/norm_exchange.hpp"
#include "glimmer/tp/tp.hpp"
#include "glimmer/kernels/linear.cuh"
#include "glimmer/kernels/embed_q4k.cuh"
#include "glimmer/prefill/linear.hpp"
#include "glimmer/prefill/transport.hpp"
#include "glimmer/weights/weights.hpp"
#ifdef GLIMMER_GGUF
#include "glimmer/kernels/gguf.cuh"
#include "glimmer/weights/gguf_tile.hpp"
#endif
#include "session.hpp"
#include "request.hpp"
#include "kv_policy.hpp"
#include <iostream>
#include <cstring>
#include <algorithm>
#include <chrono>
#include <sstream>
#include <fstream>
#include <memory>
#include <map>
#include <vector>
#include <string>
#include <cmath>
#include <climits>
#include <omp.h>
#include <exception>
#include <cstdlib>

namespace {
using namespace glimmer;
namespace d=glimmer::draft;
namespace t=glimmer::target;
namespace l=glimmer::linear;
namespace c=glimmer::comm;
using std::string;
using std::vector;
using std::cerr;
using std::cout;
using d::B;
constexpr int H=6656,I=19968,V=202048;
static_assert(sizeof(l::Hit)==sizeof(d::Candidate));
void ck(cudaError_t rc,int line){
    if(rc)throw std::runtime_error("CUDA line "+std::to_string(line)+" "+cudaGetErrorString(rc));
}
#define CU(x) ck((x),__LINE__)
void require(bool ok,string why){if(!ok)throw std::runtime_error(why);}
double now(){return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();}
int env(const char* key,int fallback){return getenv(key)?std::stoi(getenv(key)):fallback;}

__global__ void lookup(l::Weight w,const int *ids,B *out,const t::State *from,bool raw=false){
    int r=blockIdx.x,token=ids[(from?from->pos:0)+r];
    if(unsigned(token)>=V)return;
    float sum=0;
    B v[13];
    #pragma unroll
    for(int j=0;j<13;++j){
        int col=j*512+threadIdx.x;
        if(w.l.ggml==30)v[j]=reinterpret_cast<const B*>(w.codes)[token*H+col];
        else{
            auto h=w.meta[w.l.param(token,col)];
            int q=(w.codes[w.l.code(token,col)]>>((col&1)*4))&15;
            v[j]=B((q+__half2float(__ushort_as_half(h.offset)))*__half2float(__ushort_as_half(h.scale)));
        }
        sum+=float(v[j])*float(v[j]);
    }
    if(raw){
        for(int j=0;j<13;j++)out[r*H+512*j+threadIdx.x]=v[j];
        return;
    }
    __shared__ float tmp[16];
    for(int k=16;k;k/=2)sum+=__shfl_xor_sync(~0u,sum,k);
    if(!(threadIdx.x%32))tmp[threadIdx.x/32]=sum;
    __syncthreads();
    sum=tmp[threadIdx.x%16];
    for(int k=8;k;k/=2)sum+=__shfl_xor_sync(~0u,sum,k);
    float inv=1.f/sqrtf(sum/H+1e-5f);
    #pragma unroll
    for(int j=0;j<13;++j)out[r*H+512*j+threadIdx.x]=B(float(v[j])*inv);
}
static void launch_embed_lookup(const l::Weight& w,const vector<uint8_t>& host_embed,
                                const int* ids,B* out,const t::State* from,
                                int rows,cudaStream_t st,bool raw=false){
    if(w.l.ggml==12){
        if(w.codes){
            glimmer::embed_lookup_q4k<<<rows,512,0,st>>>(
                w.codes,ids,out,from?&from->pos:nullptr,w.l.n,raw);
            return;
        }
        cudaStreamCaptureStatus cap_status=cudaStreamCaptureStatusNone;
        CU(cudaStreamIsCapturing(st,&cap_status));
        require(cap_status==cudaStreamCaptureStatusNone,
                "CPU Q4_K embedding fallback cannot run inside CUDA Graph capture");
        int base=0;
        if(from)CU(cudaMemcpyAsync(&base,&from->pos,sizeof(int),cudaMemcpyDeviceToHost,st));
        CU(cudaStreamSynchronize(st));
        vector<int> h_ids(static_cast<size_t>(rows));
        CU(cudaMemcpy(h_ids.data(),ids+base,static_cast<size_t>(rows)*sizeof(int),cudaMemcpyDeviceToHost));
        vector<uint16_t> h_out(static_cast<size_t>(rows)*static_cast<size_t>(H));
        const bool has_skip=std::any_of(h_ids.begin(),h_ids.end(),[&](int id){
            return unsigned(id)>=unsigned(w.l.n);
        });
        if(has_skip){
            CU(cudaMemcpy(h_out.data(),out,h_out.size()*sizeof(uint16_t),cudaMemcpyDeviceToHost));
        }
        require(glimmer::embed_lookup_q4k_host_bf16(
                    host_embed.data(),h_ids.data(),rows,w.l.n,H,h_out.data(),raw),
                "CPU Q4_K embedding lookup failed");
        CU(cudaMemcpyAsync(out,h_out.data(),h_out.size()*sizeof(uint16_t),cudaMemcpyHostToDevice,st));
        CU(cudaStreamSynchronize(st));
        return;
    }
    if(w.l.ggml==30&&!w.codes){
        cudaStreamCaptureStatus cap_status=cudaStreamCaptureStatusNone;
        CU(cudaStreamIsCapturing(st,&cap_status));
        require(cap_status==cudaStreamCaptureStatusNone,
                "CPU BF16 embedding fallback cannot run inside CUDA Graph capture");
        int base=0;
        if(from)CU(cudaMemcpyAsync(&base,&from->pos,sizeof(int),cudaMemcpyDeviceToHost,st));
        CU(cudaStreamSynchronize(st));
        vector<int> h_ids(static_cast<size_t>(rows));
        CU(cudaMemcpy(h_ids.data(),ids+base,static_cast<size_t>(rows)*sizeof(int),cudaMemcpyDeviceToHost));
        vector<uint16_t> h_out(static_cast<size_t>(rows)*static_cast<size_t>(H));
        const bool has_skip=std::any_of(h_ids.begin(),h_ids.end(),[&](int id){
            return unsigned(id)>=unsigned(w.l.n);
        });
        if(has_skip){
            CU(cudaMemcpy(h_out.data(),out,h_out.size()*sizeof(uint16_t),cudaMemcpyDeviceToHost));
        }
        const auto* tbl=reinterpret_cast<const uint16_t*>(host_embed.data());
        for(int r=0;r<rows;++r){
            const int tok=h_ids[size_t(r)];
            if(unsigned(tok)>=unsigned(w.l.n))continue;
            const uint16_t* src=tbl+size_t(tok)*size_t(H);
            uint16_t* dst=h_out.data()+size_t(r)*size_t(H);
            if(raw){
                std::memcpy(dst,src,size_t(H)*sizeof(uint16_t));
            }else{
                double sum=0.0;
                for(int i=0;i<H;++i){
                    const float x=glimmer::bf16_bits_to_f32_host(src[i]);
                    sum+=double(x)*double(x);
                }
                const float inv=1.0f/std::sqrt(float(sum/double(H))+1e-5f);
                for(int i=0;i<H;++i){
                    dst[i]=glimmer::f32_to_bf16_rn_host(glimmer::bf16_bits_to_f32_host(src[i])*inv);
                }
            }
        }
        CU(cudaMemcpyAsync(out,h_out.data(),h_out.size()*sizeof(uint16_t),cudaMemcpyHostToDevice,st));
        CU(cudaStreamSynchronize(st));
        return;
    }
    lookup<<<rows,512,0,st>>>(w,ids,out,from,raw);
}
// lookup skips negative IDs. Do not apply the text embedding norm again.
__global__ void scatter_image(const int* ids,const t::State* state,const B* image,B* out){
    int row=blockIdx.x, token=ids[state->pos+row];
    if(token>=0)return;
    for(int i=threadIdx.x;i<H;i+=blockDim.x)out[row*H+i]=image[(-1-token)*H+i];
}
__global__ void unpack(B *src,B *a,B *b,B *v,B *gate,int n,int k){
    int i=blockIdx.x*256+threadIdx.x,r=blockIdx.y;
    B z=src[r*(2*n+2*k)+i];
    if(i<n)a[r*n+i]=z;
    else if(i<n+k)b[r*k+i-n]=z;
    else if(i<n+2*k)v[r*k+i-n-k]=z;
    else gate[r*n+i-n-2*k]=z;
}
__global__ void branch(const float *x,B *y){int i=blockIdx.x*256+threadIdx.x;y[i]=B(x[i]);}
__global__ void qdq(t::Quant z,B *x,int k){
    int i=blockIdx.y*k+blockIdx.x*128+threadIdx.x;
    x[i]=B(float(z.a[i])*float(z.scale[blockIdx.y]));
}
__global__ void get_ids(const d::Candidate *h,int *ids){ids[threadIdx.x]=h[threadIdx.x].id;}
__global__ void teacher_ids(const d::State *state,const int *sequence,int *target){
    target[threadIdx.x]=sequence[state->pos+1+threadIdx.x];
}
// Only used for short, non-wrapping prompts. Future rows cannot affect
// causal attention. Remove their draft KV slots and restore the real end.
__global__ void trim_prefix(d::State* s,d::Cache* cache,const t::State* target,int pad,bool draft){
    int i=blockIdx.x,layer=blockIdx.y;
    if(!i&&!layer&&!threadIdx.x)s->pos-=pad;
    if(!draft)return;
    for(int j=threadIdx.x;j<d::K;j+=blockDim.x){
        int idx=(target->pos+i)*d::K+j;
        cache[layer].key[idx]=B(0.f);cache[layer].value[idx]=B(0.f);
    }
}
enum class DraftTreeMode : int {
    Chain = 0,
    Pastree = 1,
};
constexpr DraftTreeMode kDefaultDraftTreeMode = DraftTreeMode::Pastree;
static const char* draft_tree_name(DraftTreeMode mode) noexcept {
    return mode == DraftTreeMode::Pastree ? "pastree" : "chain";
}
static bool parse_draft_tree(const char* raw, DraftTreeMode& out) {
    if(!raw || !*raw) return false;
    string s(raw);
    for(char& ch:s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    if(s == "pastree") { out = DraftTreeMode::Pastree; return true; }
    if(s == "chain") { out = DraftTreeMode::Chain; return true; }
    return false;
}
struct GumbelParams {
    uint64_t seed;
    double temp;
};
struct alignas(16) GumbelHit {
    double score;
    int id;
    int pad;
};
__device__ __forceinline__ GumbelHit gumbel_win(GumbelHit a, GumbelHit b) {
    return (a.score > b.score || (a.score == b.score && a.id < b.id)) ? a : b;
}
__device__ __forceinline__ double shfl_xor_f64(double x, int mask) {
    int lo = __double2loint(x);
    int hi = __double2hiint(x);
    lo = __shfl_xor_sync(0xffffffffu, lo, mask);
    hi = __shfl_xor_sync(0xffffffffu, hi, mask);
    return __hiloint2double(hi, lo);
}
__device__ __forceinline__ double philox_gumbel_f64(uint64_t seed, uint64_t abs_pos, uint32_t vocab_id) {
    uint32_t c0 = vocab_id;
    uint32_t c1 = static_cast<uint32_t>(abs_pos);
    uint32_t c2 = static_cast<uint32_t>(abs_pos >> 32);
    uint32_t c3 = 0u;
    uint32_t k0 = static_cast<uint32_t>(seed);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32);
    #pragma unroll
    for(int round = 0; round < 10; ++round) {
        uint64_t p0 = uint64_t(0xD2511F53u) * uint64_t(c0);
        uint64_t p1 = uint64_t(0xCD9E8D57u) * uint64_t(c2);
        uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        uint32_t lo0 = static_cast<uint32_t>(p0);
        uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
        uint32_t lo1 = static_cast<uint32_t>(p1);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    uint64_t bits53 = (uint64_t(c0) << 21) | (uint64_t(c1) >> 11);
    double u = (double(bits53) + 0.5) * 0x1.0p-53;
    if(u >= 1.0) u = 0x1.fffffffffffffp-1;
    return -log(-log(u));
}
__global__ void gumbel_sample_stage1(const float* x, GumbelHit* partials, int n, int offset,
                                     const t::State* target_state, int head_base_offset,
                                     const d::TreePlan* tree, const GumbelParams* params) {
    const int row = blockIdx.x;
    const int part = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint64_t abs_pos = static_cast<uint64_t>(
        target_state->pos + (tree ? int(tree->depth[row]) : (head_base_offset + row)));
    const uint64_t seed = params->seed;
    const double temp = params->temp;
    const int begin = static_cast<int>((int64_t(n) * part) / 16);
    const int end = static_cast<int>((int64_t(n) * (part + 1)) / 16);
    GumbelHit best{-INFINITY, INT_MAX, 0};
    for(int i = begin + tid; i < end; i += 256) {
        float v = float(B(x[size_t(row) * n + i])) * 0.19611613513818404f;
        double z = double(20.f * tanhf(v / 20.f));
        double g = philox_gumbel_f64(seed, abs_pos, static_cast<uint32_t>(offset + i));
        double sc = __dadd_rn(z, __dmul_rn(temp, g));
        best = gumbel_win(best, {sc, offset + i, 0});
    }
    #pragma unroll
    for(int j = 16; j > 0; j >>= 1) {
        GumbelHit other{shfl_xor_f64(best.score, j), __shfl_xor_sync(0xffffffffu, best.id, j), 0};
        best = gumbel_win(best, other);
    }
    __shared__ GumbelHit smem[8];
    if(lane == 0) smem[warp] = best;
    __syncthreads();
    if(tid < 8) {
        best = smem[tid];
        #pragma unroll
        for(int j = 4; j > 0; j >>= 1) {
            GumbelHit other{shfl_xor_f64(best.score, j), __shfl_xor_sync(0xffffffffu, best.id, j), 0};
            best = gumbel_win(best, other);
        }
        if(tid == 0) partials[row * 16 + part] = best;
    }
}
__global__ void gumbel_sample_merge(const GumbelHit* partials, d::Candidate* hits) {
    const int row = blockIdx.x;
    const int lane = threadIdx.x;
    GumbelHit best = (lane < 16) ? partials[row * 16 + lane] : GumbelHit{-INFINITY, INT_MAX, 0};
    #pragma unroll
    for(int j = 8; j > 0; j >>= 1) {
        GumbelHit other{shfl_xor_f64(best.score, j), __shfl_xor_sync(0xffffffffu, best.id, j), 0};
        best = gumbel_win(best, other);
    }
    if(lane == 0) hits[row] = {static_cast<float>(best.score), best.id};
}
__global__ void advance_prompt(d::State *state,int rows,const int *target){
    state->committed_count=rows;
    state->pos+=rows;
    for(int k=0;k<d::M;++k)state->path_indices[k]=static_cast<int8_t>(k);
    if(target)state->anchor=target[min(16,rows)-1];
}
__global__ void advance_serial(d::State *s,const int *target,d::RoundOutput *out){
    int v=target[0];s->anchor=v;s->pos++;
    s->stopped=(--s->remaining<=0||v==200008||v==200001);
    s->committed_count=1;
    s->path_indices[0]=0;
    out->count=1;out->emitted_ids[0]=v;out->pos=s->pos;out->stop_flag=s->stopped;
}
__global__ void fill_glimmer_row_scales(const tundra::core::ReasoningGateSnapshot* g,
                                        const int* ids,int m,float* out_scales){
    tundra::core::ReasoningGateSnapshot s=*g;
    if(!s.enabled||s.active_alpha==0.f){
        for(int r=0;r<m;++r)out_scales[r]=0.f;
        return;
    }
    if(s.gate_mode==static_cast<int>(tundra::core::CvecGateMode::Always)){
        for(int r=0;r<m;++r)out_scales[r]=s.active_alpha;
        return;
    }
    auto eval_scale = [](const tundra::core::ReasoningGateSnapshot& st) -> float {
        if (!st.in_reasoning) return 0.f;
        if (st.t_ramp <= 0) return (st.t_think >= st.t_start) ? st.active_alpha : 0.f;
        if (st.t_think <= st.t_start) return 0.f;
        const int dt = st.t_think - st.t_start;
        const float rf = (dt >= st.t_ramp) ? 1.f : (static_cast<float>(dt) / static_cast<float>(st.t_ramp));
        return st.active_alpha * rf;
    };
    out_scales[0]=eval_scale(s);
    for(int r=1;r<m;++r){
        const int tok=ids[r];
        if(tok==tundra::core::kMuseStartId){
            s.in_header=1;s.hdr_prev=-1;s.hdr_cur=-1;s.in_reasoning=0;
        }else if(tok==tundra::core::kMuseMessageId){
            if(s.in_header){
                s.in_reasoning=((s.hdr_prev==tundra::core::kMuseSpaceToId||
                                 s.hdr_prev==tundra::core::kMuseToId)&&
                                s.hdr_cur==tundra::core::kMuseEqSelfId)?1:0;
                s.in_header=0;
            }
        }else if(tok==s.close_id||tok==tundra::core::kMuseEomId||tok==tundra::core::kMuseEotId){
            s.in_reasoning=0;s.in_header=0;
        }else if(s.in_header){
            s.hdr_prev=s.hdr_cur;s.hdr_cur=tok;
        }else if(s.in_reasoning){
            ++s.t_think;
        }
        out_scales[r]=eval_scale(s);
    }
}
__global__ void fill_glimmer_tree_row_scales(const tundra::core::ReasoningGateSnapshot* g,
                                             const d::TreePlan* plan,
                                             float* out_scales){
    __shared__ tundra::core::ReasoningGateSnapshot states[d::MAX_TREE_N];
    const int n=min(plan->count,d::MAX_TREE_N);
    if(n<=0)return;
    states[0]=*g;
    if(!states[0].enabled||states[0].active_alpha==0.f){
        for(int r=0;r<n;++r)out_scales[r]=0.f;
        return;
    }
    if(states[0].gate_mode==static_cast<int>(tundra::core::CvecGateMode::Always)){
        for(int r=0;r<n;++r)out_scales[r]=states[0].active_alpha;
        return;
    }
    auto eval_scale = [](const tundra::core::ReasoningGateSnapshot& st) -> float {
        if (!st.in_reasoning) return 0.f;
        if (st.t_ramp <= 0) return (st.t_think >= st.t_start) ? st.active_alpha : 0.f;
        if (st.t_think <= st.t_start) return 0.f;
        const int dt = st.t_think - st.t_start;
        const float rf = (dt >= st.t_ramp) ? 1.f : (static_cast<float>(dt) / static_cast<float>(st.t_ramp));
        return st.active_alpha * rf;
    };
    out_scales[0]=eval_scale(states[0]);
    for(int r=1;r<n;++r){
        const int p=int(plan->parent[r]);
        tundra::core::ReasoningGateSnapshot s=states[(p>=0&&p<r)?p:0];
        const int tok=plan->ids[r];
        if(tok==tundra::core::kMuseStartId){
            s.in_header=1;s.hdr_prev=-1;s.hdr_cur=-1;s.in_reasoning=0;
        }else if(tok==tundra::core::kMuseMessageId){
            if(s.in_header){
                s.in_reasoning=((s.hdr_prev==tundra::core::kMuseSpaceToId||
                                 s.hdr_prev==tundra::core::kMuseToId)&&
                                s.hdr_cur==tundra::core::kMuseEqSelfId)?1:0;
                s.in_header=0;
            }
        }else if(tok==s.close_id||tok==tundra::core::kMuseEomId||tok==tundra::core::kMuseEotId){
            s.in_reasoning=0;s.in_header=0;
        }else if(s.in_header){
            s.hdr_prev=s.hdr_cur;s.hdr_cur=tok;
        }else if(s.in_reasoning){
            ++s.t_think;
        }
        states[r]=s;
        out_scales[r]=eval_scale(s);
    }
}
__device__ d::Candidate win(d::Candidate x,d::Candidate y){
    return (x.score>y.score||(x.score==y.score&&x.id<y.id))?x:y;
}
__global__ void softcap(float* x,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)x[i]=20.f*tanhf((float(B(x[i]))*0.19611613513818404f)/20.f);
}
__global__ void greedy(const float *x,d::Candidate *hits,int n,int offset){
    int t=threadIdx.x;
    d::Candidate a{-INFINITY,INT_MAX};
    __shared__ d::Candidate tmp[32];
    for(int i=t;i<n;i+=1024){
        float v=float(B(x[blockIdx.x*n+i]))*0.19611613513818404f;
        a=win(a,{20.f*tanhf(v/20.f),offset+i});
    }
    for(int j=16;j;j/=2)a=win(a,{__shfl_xor_sync(~0u,a.score,j),__shfl_xor_sync(~0u,a.id,j)});
    if(t%32==0)tmp[t/32]=a;
    __syncthreads();
    if(t<32){
        a=tmp[t];
        for(int j=16;j;j/=2)a=win(a,{__shfl_xor_sync(~0u,a.score,j),__shfl_xor_sync(~0u,a.id,j)});
        if(!t)hits[blockIdx.x]=a;
    }
}
// Diagnostic single-device simulation of the posted butterfly wire.
// Match both the local and remote casts in tp_collectives.cu at each stage.
__global__ void fold_shards(const float *xs,B *out,int count,int ranks,bool narrow){
    int i=blockIdx.x*256+threadIdx.x;
    auto cast=[=](float x){return narrow?float(B(x)):x;};
    float a=cast(xs[i])+cast(xs[count+i]);
    if(ranks==4){
        float b=cast(xs[2*count+i])+cast(xs[3*count+i]);
        a=cast(a)+cast(b);
    }
    out[i]=B(a);
}
static size_t matrix_slice_gpu_bytes(const Matrix& w,Slice slice){
    const auto [row,n,col,k]=slice;
    (void)row;
    const int tb=w.ggml?gguf::tile_bytes(w.ggml):0;
    return size_t(glimmer::weight_slice_bytes(n,col,k,w.ggml,tb));
}
struct Arena {
    vector<void*> ptr;
#ifdef GLIMMER_GGUF
    std::unique_ptr<gguf::Compute> native;
#endif
    void *pinned=nullptr;
    vector<uint8_t> host_embed;
    size_t embed_vram_bytes=0,embed_host_bytes=0;
    int embed_qtype=0;
    const char* embed_loc="vram";
    size_t bytes=0;
    template<class T> T *alloc(size_t n,const T *src=nullptr){
        T *q=nullptr;CU(cudaMalloc(&q,n*sizeof(T)));ptr.push_back(q);
        if(src)CU(cudaMemcpy(q,src,n*sizeof(T),cudaMemcpyHostToDevice));
        bytes+=n*sizeof(T);return q;
    }
    B *tensor(const Weights& w,string key){
        const auto& h=w.at(key);
        return alloc<B>(h.bytes/2,(const B*)h.data);
    }
    l::Weight weight(Matrix w,Slice slice){
        if(w.ggml){
            auto [row,n,col,k]=slice;
            require(row>=0&&n>0&&row+n<=w.n&&col>=0&&k>0&&col+k<=w.k&&
                    !(col%128)&&!(k%128),"invalid GGUF slice");
            Layout layout{n,k,col%256,w.ggml};
            // TP4 down projections split 19968 at 4992, midway through a block.
            // Retain both boundary blocks and address only the local columns.
            if(w.ggml==30){
                auto dst=alloc<uint8_t>(matrix_slice_gpu_bytes(w,slice));
                CU(cudaMemcpy2D(dst,k*2,w.codes+(size_t(row)*w.k+col)*2,w.k*2,k*2,n,cudaMemcpyHostToDevice));
                return {layout,dst,nullptr};
            }
            size_t pitch=w.k/256*w.bytes256,bytes=matrix_slice_gpu_bytes(w,slice);
            vector<int> order;
            if(w.interleaved){
                require(!(row%128)&&!(n%128),"partial GGUF RoPE head");
                for(int i=0;i<n;i++)order.push_back(i/128*128+(i%64)*2+(i%128)/64);
            }
            std::unique_ptr<uint8_t[]> tiles(new uint8_t[bytes]);
            gguf::pack_tiles(w.ggml,w.codes+row*pitch+(col/256)*w.bytes256,pitch,n,layout.groups(),
                             order.empty()?nullptr:order.data(),tiles.get());
            l::Weight packed{layout,alloc<uint8_t>(bytes,tiles.get()),nullptr};
#ifdef GLIMMER_GGUF
            auto norm=alloc<float>(n);
            native->measure(packed,norm,nullptr);
            packed.norm=norm;
#endif
            return packed;
        }
        auto p=pack(w,slice);
        return {p.layout,alloc<uint8_t>(p.layout.bytes(),p.codes.get()),alloc<Params>(p.layout.entries(),p.params.get())};
    }
    l::Weight weight(Matrix w){return weight(w,{0,w.n,0,w.k});}
    l::Weight embed(Matrix a){
        embed_qtype=a.ggml;
        if(a.ggml!=30&&a.ggml!=12){
            const size_t before=bytes;
            auto w=weight(a);
            embed_vram_bytes=bytes-before;
            embed_loc="vram";
            return w;
        }
        const size_t size=size_t(embed_table_bytes(a.n,a.k,a.ggml));
        require(size>0&&(a.ggml!=12||a.bytes256==144),"invalid GGUF embedding layout");
        if(env("GLIMMER_GPU_EMBED",0)){
            embed_vram_bytes=size;
            embed_loc="vram";
            return {{a.n,a.k,0,a.ggml},alloc<uint8_t>(size,a.codes),nullptr};
        }
        int dev=0,can_map=0;
        if(!env("GLIMMER_CPU_EMBED",0)&&cudaGetDevice(&dev)==cudaSuccess&&
           cudaDeviceGetAttribute(&can_map,cudaDevAttrCanMapHostMemory,dev)==cudaSuccess&&can_map){
            CU(cudaHostAlloc(&pinned,size,cudaHostAllocMapped|cudaHostAllocPortable));
            std::memcpy(pinned,a.codes,size);
            uint8_t *device=nullptr;
            CU(cudaHostGetDevicePointer(&device,pinned,0));
            embed_host_bytes=size;
            embed_loc="host";
            return {{a.n,a.k,0,a.ggml},device,nullptr};
        }
        host_embed.assign(a.codes,a.codes+size);
        embed_host_bytes=size;
        embed_loc="cpu";
        return {{a.n,a.k,0,a.ggml},nullptr,nullptr};
    }
    ~Arena(){for(auto p:ptr)cudaFree(p);if(pinned)cudaFreeHost(pinned);}
};
struct Mesh {
    int nr,na;
    vector<int> devices;
    bool paired=false;
    c::Group all,pairs[2];
    prefill::Group large;
    Mesh(int n,int attention,vector<int> ids):nr(n),na(attention){
        if(ids.empty())for(int i=0;i<n;++i)ids.push_back(i);
        devices=ids;
        if(n==1)return;
        bool peer=c::probe(ids);
        require(all.init(ids,peer),"TP init");
        bool ordered=true;
        for(int i=0;i<n;++i)ordered=ordered&&ids[i]==i;
        if(ordered&&all.direct()&&env("GLIMMER_PP_RSAG",1)&&env("GLIMMER_PREFILL",512)>128)
            large.init(n);
        paired=n==4&&(na==2||env("GLIMMER_DRAFT_TP",1)==2);
        if(paired)for(int i=0;i<2;++i)require(pairs[i].init({ids[2*i],ids[2*i+1]},peer),"TP pair init");
        cerr<<"tp="<<nr<<" attn="<<na<<" peer="<<all.direct()<<"\n";
    }
    void verify(){
        if(nr>1)require(all.healthy()&&large.healthy(),"TP fault");
        if(paired)require(pairs[0].healthy()&&pairs[1].healthy(),"TP pair fault");
    }
};
struct InvalidArgExit2 : std::runtime_error {
    using std::runtime_error::runtime_error;
};
static t::KvFormat to_target_kv_format(KvChoice c) noexcept {
    switch (c) {
        case KvChoice::Fp16: return t::KvFormat::Fp16;
        case KvChoice::Bf16: return t::KvFormat::Bf16;
        case KvChoice::Fp8:  return t::KvFormat::Fp8;
        case KvChoice::Q8:   return t::KvFormat::Int8;
        case KvChoice::Q4:
        case KvChoice::Auto:
        default:             return t::KvFormat::Q4;
    }
}
struct Layer {l::Weight q,k,v,gate,o,g,u,down;};
struct Rank: t::Linear {
    int device;
    int id,n,na,split=1,subgroup=8,tile=64,blocks=8;
    int head_rows=0;
    bool collect_logits=false;
    bool gpu_gumbel=false;
    DraftTreeMode draft_tree_mode=kDefaultDraftTreeMode;
    const d::TreePlan *active_head_tree=nullptr;
    GumbelParams *d_gumbel=nullptr;
    GumbelHit *gumbel_partials=nullptr;
    // Absolute prompt rows, layer-major inside each host page. Global
    // attention already has linear storage on the device. The two local
    // rings wrap independently and decode can overwrite both completely.
    vector<std::unique_ptr<char[]>> history;
    void transfer(int from,int to,bool restore){
        // Blocks of 32 positions for 8-bit attention, else rows of K and V.
        const int groups=cfg.heads==32?2:1,unit=w.split8?32:1,ring=w.split8?t::ring8/32:t::ring;
        const int bytes=groups*(w.split8?int(sizeof(t::KVBlock)):256),arrays=w.split8?39:78;
        constexpr int draft_bytes=d::K*sizeof(B);
        while(from<to){
            int page=from/d::W,off=from%d::W;
            int count=std::min(to-from,d::W-off);
            if(int(history.size())<=page){
                require(!restore&&page==int(history.size()),"missing prompt page");
                history.emplace_back(new char[size_t(d::W)*(arrays*(bytes/unit)+10*draft_bytes)]);
            }
            char* base=history[page].get();
            // All units that hold any of the rows.
            auto copy=[&](void* device,int ring,int bytes,int unit){
                int end=(from+count+unit-1)/unit;
                for(int i=from/unit,n;i<end;i+=n){
                    n=std::min(end-i,ring-i%ring);
                    auto gpu=static_cast<char*>(device)+size_t(i%ring)*bytes;
                    auto cpu=base+size_t(i%(d::W/unit))*bytes;
                    if(restore)CU(cudaMemcpy(gpu,cpu,size_t(n)*bytes,cudaMemcpyHostToDevice));
                    else CU(cudaMemcpy(cpu,gpu,size_t(n)*bytes,cudaMemcpyDeviceToHost));
                }
                base+=size_t(d::W/unit)*bytes;
            };
            for(int i=0;i<52;i++)if(i%4!=3){
                copy(w.keys[i],ring,bytes,unit);
                if(!w.split8)copy(w.values[i],ring,bytes,unit);
            }
            if(cache)for(int i=0;i<5;i++){
                copy(cache[i].key,d::W,draft_bytes,1);
                copy(cache[i].value,d::W,draft_bytes,1);
            }
            from+=count;
        }
    }
    bool skip_head=false,rsag=false,tune=false,canonical=true;
    int batch=16,dp=1,allocation=0;
    KvChoice kv_choice=KvChoice::Q8;
    size_t kv_bytes=0,kv_global_bytes=0,kv_local_bytes=0;
    bool fast_draft=env("GLIMMER_FAST_DRAFT",1);
    int proposal=0;
    bool fuse_sum=false;
    std::string pp_rows=getenv("GLIMMER_PP_ROWS")?getenv("GLIMMER_PP_ROWS"):"exact";
    std::unique_ptr<prefill::Linear> row_lt;
    c::Rank full{},attn{},draft_group{};
    prefill::Link link{};
    c::Wire wire=c::Wire::FP32;
    enum Mode {int8,mixed,bf16,qad} mode=int8;
    Arena mem;
    std::unique_ptr<Arena> image_mem;
    B* image=nullptr;
    Layer layers[52];
    int sim=env("GLIMMER_SIM_TP",0),sim_attn=env("GLIMMER_SIM_ATTN",sim);
    std::unique_ptr<prefill::Linear> wide;
    const char* save=getenv("GLIMMER_PP_SAVE");
    bool teacher=getenv("GLIMMER_TEACHER")!=nullptr;
    bool directed=env("GLIMMER_REPLAY_ACCEPTANCE",0);
    l::Weight simulated[52][2][4]{};
    float *partial_rows=nullptr;
    l::Weight head,embedding;
    std::map<string,l::Weight> draft_weights;
    cudaStream_t stream{};
    t::Config cfg{};
    t::Workspace w{};
    d::Model model{};
    d::Ops ops{};
    d::Scratch *buf=nullptr;
    d::State *state=nullptr;
    d::Cache *cache=nullptr;
    d::RoundOutput *out=nullptr,*host=nullptr;
    B *concat;
    float *sum,*tmp,*logits;
    tundra::core::ReasoningGateSnapshot *d_cvec_gate=nullptr;
    float *d_cvec_prefill_scale=nullptr,*d_cvec_decode_scales=nullptr;
    d::Candidate *hits;
    int *prompt,*halves;
    size_t size;
    size_t compute_scratch_bytes=0;
    void *scratch;
    std::unique_ptr<t::Engine> engine;
    std::unique_ptr<Graph> pre,early,tail,decode;
    void use(){CU(cudaSetDevice(device));}
    // External events are diagnostic only. Do not time throughput with them.
    bool profiling=false;
    vector<std::pair<const char*,cudaEvent_t>> trace;
    void clear_trace(){
        for(auto e:trace)cudaEventDestroy(e.second);
        trace.clear();
    }
    void mark(const char* next) override {
        if(!profiling)return;
        cudaEvent_t e;
        CU(cudaEventCreate(&e));
        trace.emplace_back(next,e);
        cudaStreamCaptureStatus status;
        CU(cudaStreamIsCapturing(stream,&status));
        CU(cudaEventRecordWithFlags(e,stream,status==cudaStreamCaptureStatusActive?
                                    cudaEventRecordExternal:cudaEventRecordDefault));
    }
    void stages(){
        std::map<string,float> times;
        for(size_t i=1;i<trace.size();i++){
            float ms;
            CU(cudaEventElapsedTime(&ms,trace[i-1].second,trace[i].second));
            times[trace[i-1].first]+=ms;
        }
        if(!times.empty()){
            cerr<<"stages";
            for(auto& t:times)cerr<<" "<<t.first<<"="<<t.second;
            cerr<<"\n";
        }
    }
    ~Rank(){cudaSetDevice(device);clear_trace();cudaStreamDestroy(stream);cudaFreeHost(host);}
    Rank(Mesh& mesh,int i,const Weights& wt,const Weights& dr,int capacity,const Control& control,
         KvChoice requested_kv=KvChoice::Auto,DraftTreeMode tree_mode=kDefaultDraftTreeMode)
        :device(mesh.devices[i]),id(i),n(mesh.nr),na(mesh.na),draft_tree_mode(tree_mode){
        use();CU(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        CU(cudaHostAlloc(&host,sizeof(*host),cudaHostAllocDefault));
        subgroup=env("GLIMMER_SG",8);split=env("GLIMMER_SPLIT",1);tile=env("GLIMMER_TILE",0);
        tune=env("GLIMMER_TUNE",1);canonical=env("GLIMMER_CANONICAL",1);blocks=env("GLIMMER_BLOCKS",8);rsag=env("GLIMMER_RSAG",0);
        fuse_sum=n>1&&mesh.all.direct()&&env("GLIMMER_SUM_NORM",1)&&!getenv("GLIMMER_STRICT_FP32");
        // All exchanges sharing an epoch must use the same CTA geometry.
        if(fuse_sum)blocks=16;
        proposal=env("GLIMMER_PROPOSAL",n==1?3:n==2?5:7);
        require(proposal>=-1&&proposal<=15,"invalid proposal mask");
        link=mesh.large.links[id];
        full=mesh.all[id];attn=na<n?mesh.pairs[id/2][id%2]:full;
        batch=((teacher&&!env("GLIMMER_TF_WIDE",0))||sim||directed||getenv("GLIMMER_AUDIT"))?16:env("GLIMMER_PREFILL",512);
        require(is_valid_prefill_batch(batch),"invalid prefill width");
        batch=clamp_prefill_batch_to_capacity(batch,capacity);
        if(batch>128){
            string method=getenv("GLIMMER_PP_METHOD")?getenv("GLIMMER_PP_METHOD"):"exact";
            select_method(method,env("GLIMMER_PP_TILE",0));
            w.cursor=mem.alloc<int>(1);
        }
        dp=n==1?1:env("GLIMMER_DRAFT_TP",1);
        require(dp==1||dp==2,"invalid draft TP");
        if(dp==2)draft_group=n==2?full:mesh.pairs[id/2][id%2];
        if(control.additive&&!control.directions.empty()){
            cfg.add_directions=mem.alloc<float>(control.directions.size(),control.directions.data());
            cfg.add_layer_mask=control.layer_mask;
            d_cvec_gate=mem.alloc<tundra::core::ReasoningGateSnapshot>(1);
            d_cvec_prefill_scale=mem.alloc<float>(1);
            d_cvec_decode_scales=mem.alloc<float>(16);
            CU(cudaMemset(d_cvec_gate,0,sizeof(*d_cvec_gate)));
            CU(cudaMemset(d_cvec_prefill_scale,0,sizeof(float)));
            CU(cudaMemset(d_cvec_decode_scales,0,16*sizeof(float)));
            cfg.add_prefill_scale=d_cvec_prefill_scale;
            cfg.add_decode_scales=d_cvec_decode_scales;
        }else if(!control.directions.empty()){
            cfg.directions=mem.alloc<float>(control.directions.size(),control.directions.data());
            cfg.first=control.first;
            cfg.last=control.last;
            cfg.scale=control.scale;
        }
        cfg.fused=env("GLIMMER_FUSED",1);
        require(!sim||(n==1&&(sim==2||sim==4)&&(sim_attn==2||sim_attn==sim)),"invalid simulated topology");
        if(sim)partial_rows=mem.alloc<float>(sim*16*H);
        const bool tiles=wt.matrices().at("lm_head").ggml!=0;
        int ar=id%na,q=4096/na,kv=na==1?256:128,ff=I/n;
        // Concrete KV choice is resolved once by the caller (runner_main / fit_memory / open_stream).
        // Never re-read env here so explicit --kv-type auto overrides env consistently for both GGUF and packed INT4.
        kv_choice=(requested_kv==KvChoice::Auto)?kv_default_concrete(tiles):requested_kv;
        const bool use_split8=kv_uses_split8(kv_choice,tiles);
        w.kv_fmt=to_target_kv_format(kv_choice);
        w.wide_kv=(kv_choice==KvChoice::Q8);
        if(use_split8){
            w.packed=(kv_choice==KvChoice::Q4);
            w.split8=256;
            while(w.split8*128<capacity)w.split8*=2;
        }else{
            w.packed=false;
            w.split8=0;
        }
        if(batch>128&&capacity<=32768&&!w.split8&&!tiles&&w.kv_fmt!=t::KvFormat::Bf16){
            w.decoded_k=mem.alloc<B>(size_t(capacity)*kv);
            w.decoded_v=mem.alloc<B>(size_t(capacity)*kv);
        }
        cfg.heads=32/na;cfg.ffn=ff;cfg.phase=(id*ff)%256;
        allocation=cfg.bucket=capacity;cfg.chunk=env("GLIMMER_CHUNK",256);
        w.fine=false;
#ifdef GLIMMER_GGUF
        if(tiles||(!dr.matrices().empty()&&dr.matrices().at("fc").ggml))
            mem.native=std::make_unique<gguf::Compute>(nullptr);
#endif
        embedding=mem.embed(wt.matrices().at("model.language_model.embed_tokens"));
        if(tiles)cfg.fused=false;
        head=mem.weight(wt.matrices().at("lm_head"),{id*(V/n),V/n,0,H});
        cfg.final=mem.tensor(wt,"model.language_model.norm.weight");
        for(int j=0;j<52;++j){
            string root="model.language_model.layers."+std::to_string(j)+".";
            auto proj=[&](string p,int r,int rows,int col,int k){
                return mem.weight(wt.matrices().at(root+p+"_proj"),{r,rows,col,k});
            };
            int kr=ar*2/na;
            auto& a=layers[j];
            a.q=proj("self_attn.q",ar*q,q,0,H);
            a.gate=proj("self_attn.gate",ar*q,q,0,H);
            a.k=proj("self_attn.k",kr*128,kv,0,H);
            a.v=proj("self_attn.v",kr*128,kv,0,H);
            if(sim){
                for(int r=0;r<sim_attn;r++)simulated[j][0][r]=proj("self_attn.o",0,H,r*q/sim_attn,q/sim_attn);
                for(int r=0;r<sim;r++)simulated[j][1][r]=proj("mlp.down",0,H,r*ff/sim,ff/sim);
            }else{
                a.o=proj("self_attn.o",0,H,ar*q,q);
                a.down=proj("mlp.down",0,H,id*ff,ff);
            }
            a.g=proj("mlp.gate",id*ff,ff,0,H);
            a.u=proj("mlp.up",id*ff,ff,0,H);
            auto norm=[&](string p){return mem.tensor(wt,root+p+"_layernorm.weight");};
            cfg.layers[j]={norm("input"),norm("post_attention"),norm("pre_feedforward"),norm("post_feedforward")};
            if(w.split8){
                int positions=j%4==3?(capacity+63)/64*64:t::ring8;
                size_t blocks=size_t(positions/32)*(kv/128);
                const size_t blk_bytes=(j%4==3&&w.packed)?sizeof(t::KVPacked):sizeof(t::KVBlock);
                w.keys[j]=j%4==3&&w.packed?(void*)mem.alloc<t::KVPacked>(blocks):mem.alloc<t::KVBlock>(blocks);
                if(!dr.matrices().empty()){
                    const size_t sblocks=size_t(kv/128);
                    w.shadow_keys[j]=(j%4==3&&w.packed)?(void*)mem.alloc<t::KVPacked>(sblocks):mem.alloc<t::KVBlock>(sblocks);
                    CU(cudaMemset(w.shadow_keys[j],0,sblocks*blk_bytes));
                }
                const size_t layer_bytes=blocks*blk_bytes;
                (j%4==3?kv_global_bytes:kv_local_bytes)+=layer_bytes;
                kv_bytes+=layer_bytes;
                continue;
            }
            const size_t head_bytes=(j%4==3)?t::kv_global_head_bytes(w.kv_fmt):size_t(256);
            const size_t slots=(j%4==3)?size_t(capacity):size_t(t::ring);
            size_t bytes=slots*head_bytes*(kv/128);
            w.keys[j]=mem.alloc<char>(bytes);w.values[j]=mem.alloc<char>(bytes);
            if(!dr.matrices().empty()){
                const size_t sbytes=size_t(d::M)*head_bytes*size_t(kv/128);
                w.shadow_keys[j]=mem.alloc<char>(sbytes);w.shadow_values[j]=mem.alloc<char>(sbytes);
                CU(cudaMemset(w.shadow_keys[j],0,sbytes));
                CU(cudaMemset(w.shadow_values[j],0,sbytes));
            }
            const size_t layer_bytes=bytes*2;
            (j%4==3?kv_global_bytes:kv_local_bytes)+=layer_bytes;
            kv_bytes+=layer_bytes;
        }
        if(!dr.matrices().empty()){
            w.d_keys=mem.alloc<void*>(52,w.keys);
            w.d_values=mem.alloc<void*>(52,w.values);
            w.d_shadow_keys=mem.alloc<void*>(52,w.shadow_keys);
            w.d_shadow_values=mem.alloc<void*>(52,w.shadow_values);
        }
        const size_t scratch_start=mem.bytes;
        auto b=[&](int k){return mem.alloc<B>(batch*k);};
        w.state=mem.alloc<t::State>(1);w.res=b(H);w.branch=b(H);w.x=b(std::max(ff,H));
        w.q=b(q);w.k=b(kv);w.v=b(kv);w.gate=b(q);w.g=b(ff);w.up=b(ff);w.taps=b(5*H);
        // GGUF projections quantize inside the kernels.
        w.z={mem.alloc<signed char>(tiles?1:batch*I),mem.alloc<half>(batch),mem.alloc<int>(batch*80),mem.alloc<float>(batch),0};

        concat=b(tiles?(dr.matrices().empty()?1:5*H):std::max({ff*2,q*2+kv*2,5*H}));
        const int sums=tiles&&n==1?1:batch*H;
        sum=mem.alloc<float>(sums);tmp=mem.alloc<float>(sums);
        logits=mem.alloc<float>(16*V/n);hits=mem.alloc<d::Candidate>(16);
        d_gumbel=mem.alloc<GumbelParams>(1);gumbel_partials=mem.alloc<GumbelHit>(16*16);
        CU(cudaMemset(d_gumbel,0,sizeof(GumbelParams)));
        CU(cudaMemset(gumbel_partials,0,sizeof(GumbelHit)*16*16));
        prompt=mem.alloc<int>(capacity);halves=mem.alloc<int>(batch*4);
        buf=mem.alloc<d::Scratch>(1);state=mem.alloc<d::State>(1);
        cache=dr.matrices().empty()?nullptr:mem.alloc<d::Cache>(5);out=mem.alloc<d::RoundOutput>(1);
        size=(tiles?24ULL:batch>128?132ULL:80ULL)<<20;
        scratch=mem.alloc<char>(size);
        const size_t scratch_pre_draft=mem.bytes;
        CU(cudaMemset(hits,0,sizeof(*hits)*16));CU(cudaMemset(w.z.amax,0,64));
        if(!dr.matrices().empty())init_draft(dr);
        require(cfg.chunk==128||cfg.chunk==256||cfg.chunk==512||cfg.chunk==1024,"attention chunk");
        int splits=(std::max(capacity,t::ring+cfg.chunk)+cfg.chunk-1)/cfg.chunk;
        size_t partials=size_t(batch)*cfg.heads*splits;
        // GGUF runs and very long contexts bound the workspace and fold the
        // splits in waves. Local attention at M128 needs all of its splits.
        const size_t limit=size_t(env("GLIMMER_ATTN_MB",48))*(1<<20)/sizeof(t::Partial);
        if((tiles||capacity>65536)&&partials>limit){
            partials=std::max(limit,size_t(128*cfg.heads*((t::ring+cfg.chunk)/cfg.chunk+1)));
            w.cells=int(partials);
        }
        if(w.split8){
            const size_t vectors=size_t(batch)*cfg.heads;
            w.cells=int(std::min(vectors*std::max((capacity+w.split8-1)/w.split8,t::window/256+2),
                                 (size_t(env("GLIMMER_ATTN_MB",48))<<20)/sizeof(t::Mean)));
            require(w.cells>=int(4*vectors),"attention workspace");
            partials=(w.cells*sizeof(t::Mean)+sizeof(t::Partial)-1)/sizeof(t::Partial);
        }
        if(!w.split8&&w.fine){
            partials=std::max(partials,size_t(cfg.heads)*1024);
        }
        if(capacity>32768){
            // Check each rank after packing, before allocating the large
            // split workspace. Leave room for graph instantiation.
            size_t available,total;
            CU(cudaMemGetInfo(&available,&total));
            require(available>=partials*sizeof(t::Partial)+(256ULL<<20),
                    "insufficient free VRAM on rank "+std::to_string(id)+", lower --max-context");
        }
        const size_t partial_start=mem.bytes;
        w.partial=mem.alloc<t::Partial>(partials);
        compute_scratch_bytes=(scratch_pre_draft-scratch_start)+(mem.bytes-partial_start);
        const int kv_mib=int(double(kv_bytes)/1048576.0+0.5);
        const int gkv_mib=int(double(kv_global_bytes)/1048576.0+0.5);
        const int lkv_mib=int(double(kv_local_bytes)/1048576.0+0.5);
        const int scratch_mib=int(double(compute_scratch_bytes)/1048576.0+0.5);
        const double emb_mib=double(mem.embed_vram_bytes?mem.embed_vram_bytes:mem.embed_host_bytes)/1048576.0;
        cerr<<"rank "<<id<<" kv_type="<<kv_choice_name(kv_choice)
            <<" capacity="<<capacity
            <<" kv_vram_mib="<<kv_mib<<" (global="<<gkv_mib<<" local="<<lkv_mib<<")"
            <<" ubatch="<<batch
            <<" compute_scratch_mib="<<scratch_mib
            <<" embed="<<embed_qtype_name(mem.embed_qtype)<<"("<<mem.embed_loc<<","<<int(emb_mib+0.5)<<"MiB)"
            <<" device bytes "<<mem.bytes<<"\n";
    }
    void select_method(string method,int width){
        using Method=prefill::Method;
        const std::map<string,Method> methods={{"exact",Method::Exact},{"blocks",Method::Blocks},
            {"bf16",Method::LtBF16},{"fp16",Method::LtHalf},{"fp16f",Method::LtHalfFloat}};
        wide=std::make_unique<prefill::Linear>(methods.at(method),width);
        if(pp_rows!="exact"&&pp_rows!="a8"){
            require(pp_rows=="bf16"||pp_rows=="fp16"||pp_rows=="fp16f","invalid mix prefill");
            row_lt=std::make_unique<prefill::Linear>(methods.at(pp_rows),width);
        }
    }
    void init_draft(const Weights& dr){
        model.parts=dp;
        for(auto& [k,v]:dr.matrices()){
            if(dp==1||k=="fc")draft_weights[k]=mem.weight(v);
            else if(k.find(".o_proj")!=string::npos||k.find(".down_proj")!=string::npos)
                draft_weights[k]=mem.weight(v,{0,v.n,(id%2)*(v.k/2),v.k/2});
            else draft_weights[k]=mem.weight(v,{(id%2)*(v.n/2),v.n/2,0,v.k});
        }
        model.fc=&draft_weights.at("fc");
        auto get=[&](string k){return mem.tensor(dr,k);};
        model.hidden_norm=get("hidden_norm.weight");model.norm=get("norm.weight");
        model.selector={get("candidate_selector.hidden_projection.weight"),get("candidate_selector.predecessor_codebook"),get("candidate_selector.successor_codebook")};
        for(int j=0;j<5;++j){
            string root="layers."+std::to_string(j)+".";
            auto proj=[&](string p){return &draft_weights.at(root+p+"_proj");};
            auto norm=[&](string p){return get(root+p+".weight");};
            auto conv=[&](string p){return d::Conv{get(root+p+".kernel_projection.weight"),get(root+p+".base_kernel")};};
            model.layers[j]={proj("self_attn.q"),proj("self_attn.k"),proj("self_attn.v"),proj("self_attn.o"),
                proj("mlp.gate"),proj("mlp.up"),proj("mlp.down"),norm("input_layernorm"),norm("post_attention_layernorm"),
                norm("self_attn.q_norm"),norm("self_attn.k_norm"),conv("attention_conv"),conv("mlp_conv")};
        }
        ops={this,dlinear,embed,dhead,verify,publish,l::conv_projection};
#ifdef GLIMMER_GGUF
        if(draft_weights.at("fc").l.ggml){
            // Joint K/V, split FC and split convolutions read packed INT4.
            proposal=proposal<0?-1:2;
            ops.project_pair=project_gguf;
            ops.context_kv=context_kv;
        }else
#endif
        if(env("GLIMMER_DRAFT_FUSE",1))ops.project_pair=project_pair;
    }

    void run(l::Job& j,cudaStream_t st,bool draft=false){
#ifdef GLIMMER_GGUF
        if(j.w[0].l.ggml)return mem.native->run(j,scratch,size,logits,st);
#endif
        j.subgroup=subgroup;
        if(j.head==l::Head::none){
            j.tile=tile;
            if(j.w[0].l.n<=6656)j.split=std::min(split,j.w[0].l.groups());
            if(tune){
                int width=0;for(int i=0;i<j.count;i++)width+=j.w[i].l.n;
                j.split=std::min(j.w[0].l.groups(),width>=16000?1:width>=8000?4:width>=3600&&j.w[0].l.k==H?4:8);
                // Keep the panel kernel for full A8 down. Compact K quarters
                // preserve the same reduction tree across TP sizes.
                if(!tile&&j.a.a&&j.m==16&&j.w[0].l.k==I)j.tile=16;
                if(!j.a.a&&width==H&&j.w[0].l.k>=4992&&j.w[0].l.k<=I)j.split=2;
                if(fast_draft&&draft&&((width==H&&j.w[0].l.k==4096/dp)||width==I/2))
                    j.split=2;
                if(canonical&&j.a.a){
                    if(j.count==4)j.split=4;
                    if(j.count==2)j.split=1;
                    if(j.count==1&&j.w[0].l.n==H){
                        int k=j.w[0].l.k;
                        j.split=k>=4992?k/4992:k/1024;
                        j.quarters=j.split>1;j.half_sums=halves;
                    }
                }
                j.compact=j.a.a!=nullptr&&j.split>1;
            }
        }
        if(j.m>128){
            auto& path=row_lt&&!draft&&mode==mixed&&j.x?row_lt:wide;
            CU(path->run(j,scratch,size,st,draft));
        }
        else CU(l::launch(j,scratch,size,st));
    }
    bool fused(int m)const{return m==16&&fuse_sum&&wire==c::Wire::BF16;}
    bool sum_norm(t::Op op,int m,t::Workspace& z,const B* post,const B* pre,
                  t::Quant quant,bool final,cudaStream_t st)override{
        if((m==1||m==16)&&n==1&&mem.native&&head.l.ggml&&!sim&&!quant.a&&!quant.amax&&!cfg.directions&&!cfg.add_directions&&!cfg.residual){
            mem.native->norm(m,z.res,z.branch,post,pre,z.x,final,scratch,st);
            return true;
        }
        if(!fused(m)||(op==t::Op::o&&na==1))return false;
        mark("comm");
        CU(c::sum_norm(op==t::Op::o?attn:full,tmp,{z.res,z.x,post,pre,quant,final},st));
        mark("verify");
        return true;
    }
    bool gather(int m,t::Workspace& z,const t::Means& p,cudaStream_t st)override{
        if((m!=1&&m!=16)||!mem.native||!head.l.ggml||sim)return false;
        mem.native->gather(m,p,z.gate,z.x,scratch,st);
        return true;
    }
    void maximum(t::Op op,int m,float *a,cudaStream_t st)override{
        mark("comm");
        for(int i=0;i<m;i+=128)c::amax(op==t::Op::o?attn:full,a+i,a+i,st,std::min(m,128));
        mark("verify");
    }
    void project(t::Op op,int i,int m,int width,t::Workspace& z,cudaStream_t st)override{
        bool row=op==t::Op::o||op==t::Op::down;
        if(m>128&&profiling)mark(op==t::Op::o?"o":op==t::Op::down?"down":op==t::Op::qkvg?"qkvg":op==t::Op::gate_up?"gate_up":"head");
        if(op==t::Op::head&&skip_head){
            if(mem.native)mem.native->forget();
            return;
        }
        if(op==t::Op::head&&head_rows)m=head_rows;
        l::Job j;j.m=m;
        if(mode==int8||(mode==mixed&&(!row||(cfg.wide_a8&&m>128))))j.a={z.z.a,z.z.scale,z.z.sum};
        else{
            if(mode==qad)qdq<<<dim3(width/128,m),128,0,st>>>(z.z,z.x,width);
            j.x=z.x;
        }
        if(op==t::Op::head){
            int head_base_offset=0;
            if(m>16){
                head_base_offset=m-16;
                if(j.a.a){
                    j.a.a+=(m-16)*H;
                    j.a.scale+=m-16;
                    j.a.sums+=(m-16)*(H/256);
                }else j.x+=(m-16)*H;
                j.m=m=16;
            }
            mark("head");j.w[0]=head;j.base_id=id*head.l.n;
            if(gpu_gumbel){
                j.out=logits;j.head=l::Head::none;
                run(j,st);
                gumbel_sample_stage1<<<dim3(m,16),256,0,st>>>(
                    logits,gumbel_partials,head.l.n,j.base_id,
                    w.state,head_base_offset,active_head_tree,d_gumbel);
                gumbel_sample_merge<<<m,32,0,st>>>(gumbel_partials,hits);
                if(collect_logits)softcap<<<(m*head.l.n+255)/256,256,0,st>>>(logits,m*head.l.n);
            }else if(m>=3){
                if(teacher||save||(collect_logits&&head_rows))j.out=logits;
                j.head=l::Head::greedy;j.top=reinterpret_cast<l::Hit*>(hits);
                run(j,st);
            }else{
                j.out=logits;run(j,st);
                greedy<<<m,1024,0,st>>>(logits,hits,head.l.n,j.base_id);
                if(collect_logits)softcap<<<(m*head.l.n+255)/256,256,0,st>>>(logits,m*head.l.n);
            }
            if(n>1){mark("comm");c::merge(full,hits,hits,false,st);}
            mark("commit");
            get_ids<<<1,m,0,st>>>(hits,buf->target);
            return;
        }
        auto& a=layers[i];
        if(row&&sim){
            int down=op==t::Op::down,ranks=down?sim:sim_attn,k=width/ranks;
            for(int r=0;r<ranks;r++){
                CU(cudaMemcpy2DAsync(concat,k*sizeof(B),z.x+r*k,width*sizeof(B),
                                     k*sizeof(B),m,cudaMemcpyDeviceToDevice,st));
                l::Job part;part.m=m;part.w[0]=simulated[i][down][r];part.x=concat;
                part.out=partial_rows+r*m*H;
                run(part,st);
            }
            fold_shards<<<m*H/256,256,0,st>>>(partial_rows,z.branch,m*H,ranks,wire==c::Wire::BF16);
        }else if(row){
            j.w[0]=op==t::Op::o?a.o:a.down;
            if(m<3&&mode==mixed){
                // Match the M16 BF16 MMA reduction order for the serial oracle.
                CU(cudaMemsetAsync(z.x+m*width,0,(16-m)*width*sizeof(B),st));
                j.m=16;
            }
            if(n==1||(op==t::Op::o&&na==1)){j.rounded=z.branch;run(j,st);}
            else{
                j.out=tmp;run(j,st);
                // The down branch must restore the x/g swap before sum_norm.
                if(fused(m))return;
                mark("comm");
                if(m>128&&link.size&&(op!=t::Op::o||n==na)){
                    CU(prefill::sum(link,tmp,sum,z.branch,m,wire==c::Wire::BF16,env("GLIMMER_PP_CTAS",12),st));
                    mark("verify");
                    return;
                }
                for(int r=0;r<m;r+=128)
                    CU(c::sum(op==t::Op::o?attn:full,tmp+r*H,sum+r*H,std::min(128,m)*H,wire,
                              m>128?env("GLIMMER_PP_RSAG",1):rsag,blocks,256,st));
                mark("verify");branch<<<m*H/256,256,0,st>>>(sum,z.branch);
            }
        }else if(op==t::Op::qkvg){
            j.count=4;j.w[0]=a.q;j.w[1]=a.k;j.w[2]=a.v;j.w[3]=a.gate;
            if(cfg.fused||a.q.l.ggml){
                j.direct[0]=z.q;j.direct[1]=z.k;j.direct[2]=z.v;j.direct[3]=z.gate;
                run(j,st);
            }else{
                j.rounded=concat;run(j,st);
                unpack<<<dim3((a.q.l.n+a.k.l.n)/128,m),256,0,st>>>(concat,z.q,z.k,z.v,z.gate,a.q.l.n,a.k.l.n);
            }
        }else if(cfg.fused&&m>=3){
            j.count=2;j.w[0]=a.g;j.w[1]=a.u;j.rounded=z.g;
            j.swiglu=true;j.single_silu=env("GLIMMER_SINGLE_SILU",1);
            run(j,st);
        }else{
            j.count=2;j.w[0]=a.g;j.w[1]=a.u;
            if(a.g.l.ggml){
                j.direct[0]=z.g;j.direct[1]=z.up;
                run(j,st);
                return;
            }
            j.rounded=concat;
            run(j,st);
            unpack<<<dim3(a.g.l.n/128,m),256,0,st>>>(concat,z.g,nullptr,nullptr,z.up,a.g.l.n,0);
        }
    }
    static cudaError_t project_pair(void* u,const d::Layer& layer,d::Scratch* b,bool qkv,cudaStream_t st){
        auto& r=*static_cast<Rank*>(u);
        auto weight=[](const void* h){return *static_cast<const l::Weight*>(h);};
        l::Job j;
        j.x=b->prepared;
        if(qkv){
            j.count=3;j.split=8;j.q_split=4*r.dp;
            j.w[0]=weight(layer.q);j.w[1]=weight(layer.k);j.w[2]=weight(layer.v);
            j.direct[0]=b->q;j.direct[1]=b->k;j.direct[2]=b->v;
        }else{
            j.count=2;j.split=r.dp;j.swiglu=true;j.single_silu=false;
            j.w[0]=weight(layer.gate);j.w[1]=weight(layer.up);j.rounded=b->gate;
        }
        return l::launch(j,r.scratch,r.size,st);
    }
#ifdef GLIMMER_GGUF
    static cudaError_t project_gguf(void* u,const d::Layer& layer,d::Scratch* b,bool qkv,cudaStream_t st){
        auto& r=*static_cast<Rank*>(u);
        auto weight=[](const void* h){return *static_cast<const l::Weight*>(h);};
        l::Job j;
        j.x=b->prepared;
        if(qkv){
            j.count=3;
            j.w[0]=weight(layer.q);j.w[1]=weight(layer.k);j.w[2]=weight(layer.v);
            j.direct[0]=b->q;j.direct[1]=b->k;j.direct[2]=b->v;
        }else{
            j.count=2;
            j.w[0]=weight(layer.gate);j.w[1]=weight(layer.up);
            j.direct[0]=b->gate;j.direct[1]=b->up;
        }
        r.mem.native->run(j,r.scratch,r.size,nullptr,st);
        // The drafter rounds SiLU to BF16 before the product.
        if(!qkv)t::swiglu(16,j.w[0].l.n,b->gate,b->up,b->gate,{},st,true);
        return cudaGetLastError();
    }
    static cudaError_t context_kv(void* u,const d::Model& m,const B* x,B*const* out,cudaStream_t st){
        auto& r=*static_cast<Rank*>(u);
        l::Weight w[10];
        for(int i=0;i<5;i++){
            w[2*i]=*static_cast<const l::Weight*>(m.layers[i].k);
            w[2*i+1]=*static_cast<const l::Weight*>(m.layers[i].v);
        }
        r.mem.native->run(x,16,w,out,10,r.scratch,r.size,st);
        return cudaGetLastError();
    }
#endif
    static cudaError_t dlinear(void *u,const void *wt,const B *x,B *y,int m,int n,int k,cudaStream_t st){
        auto& r=*(Rank*)u;
        l::Job j;j.x=x;j.rounded=y;j.m=m;j.w[0]=*(const l::Weight*)wt;
        if(j.w[0].l.n!=n||j.w[0].l.k!=k)return cudaErrorInvalidValue;
        // Split O and down over the two matching ranks. The tap
        // projection shares their output width but stays replicated.
        if(r.dp==2&&n==H&&k!=5*H){
            j.rounded=nullptr;j.out=r.tmp;
            r.run(j,st,true);
            r.mark("comm");CU(c::sum(r.draft_group,r.tmp,r.sum,m*H,r.wire,false,r.blocks,256,st));
            r.mark("draft");branch<<<m*H/256,256,0,st>>>(r.sum,y);
        }else r.run(j,st,true);
        return cudaGetLastError();
    }
    static cudaError_t embed(void *u,const int *ids,B *y,cudaStream_t st){
        auto& r=*(Rank*)u;
        launch_embed_lookup(r.embedding,r.mem.host_embed,ids,y,nullptr,16,st,env("GLIMMER_DRAFT_RAW",1)!=0);
        return cudaGetLastError();
    }
    static cudaError_t dhead(void *u,const B *x,d::Candidate *y,cudaStream_t st){
        auto& r=*(Rank*)u;
        r.mark("head");l::Job j;j.x=x+H;j.m=15;j.w[0]=r.head;j.head=l::Head::draft16;
        j.base_id=r.head.l.n*r.id;j.top=reinterpret_cast<l::Hit*>(y);
        r.run(j,st);
        if(r.n>1){r.mark("comm");c::merge(r.full,y,y,true,st);}
        r.mark("draft");
        return cudaGetLastError();
    }
    static cudaError_t verify(void *u,const d::State*,const int *ids,int*,B*,cudaStream_t st){
        auto& r=*(Rank*)u;
        launch_embed_lookup(r.embedding,r.mem.host_embed,ids,r.w.res,nullptr,16,st);
        if(r.cfg.add_directions&&r.d_cvec_gate&&r.d_cvec_decode_scales)
            fill_glimmer_row_scales<<<1,1,0,st>>>(r.d_cvec_gate,ids,16,r.d_cvec_decode_scales);
        r.engine->shadow(16,st);return cudaGetLastError();
    }
    static cudaError_t publish(void *u,const d::State *s,cudaStream_t st){
        ((Rank*)u)->engine->commit(&s->commit_k,st);return cudaGetLastError();
    }
    void prefill(int rows,bool last,bool with_draft,int pad=0){
        launch_embed_lookup(embedding,mem.host_embed,prompt,w.res,w.state,rows,stream);
        if(image)scatter_image<<<rows,512,0,stream>>>(prompt,w.state,image,w.res);
        skip_head=!last||directed;
        head_rows=rows-pad;
        engine->shadow(rows,stream,last,/*is_prefill=*/true);engine->commit(rows-pad-1,stream);
        head_rows=0;
        skip_head=false;
        if(directed&&last)teacher_ids<<<1,16,0,stream>>>(state,prompt,buf->target);
        advance_prompt<<<1,1,0,stream>>>(state,rows,last?buf->target:nullptr);
        mark("fc_kv");
        if(with_draft&&rows>16)
            CU(d::prefix(model,ops,state,w.taps,cache,rows,concat,w.branch,w.x,w.g,w.up,stream));
        else if(!last&&with_draft)CU(d::append(model,ops,state,w.taps,cache,buf,stream));
        if(pad)trim_prefix<<<dim3(pad,5),256,0,stream>>>(state,cache,w.state,pad,with_draft);
        CU(cudaGetLastError());
    }
    void round(bool serial,bool sync_draft=false){
        mark(serial?"verify":"draft");
        if(serial){
            if(sync_draft&&cache)CU(d::append(model,ops,state,w.taps,cache,buf,stream));
            launch_embed_lookup(embedding,mem.host_embed,&state->anchor,w.res,nullptr,1,stream);
            if(cfg.add_directions&&d_cvec_gate&&d_cvec_decode_scales)
                fill_glimmer_row_scales<<<1,1,0,stream>>>(d_cvec_gate,&state->anchor,1,d_cvec_decode_scales);
            engine->shadow(1,stream);engine->commit(0,stream);
            advance_serial<<<1,1,0,stream>>>(state,buf->target,out);
        }else{
            const bool use_tree=(draft_tree_mode==DraftTreeMode::Pastree)&&!directed;
            if(proposal<0){
                CU(d::append(model,ops,state,w.taps,cache,buf,stream));
                CU(d::draft16(model,ops,state,cache,buf,stream,use_tree));
            }else{
                d::Proposal plan{static_cast<float*>(scratch),dp==2?&draft_group:nullptr,
                                 bool(proposal&1),bool(proposal&2),bool(proposal&4),bool(proposal&8),use_tree};
                CU(d::propose(model,ops,state,w.taps,cache,buf,plan,stream));
            }
            mark("verify");
            if(directed){
                // Acceptance on a fixed trajectory. Every row that can be
                // committed has the same input as the proposal. No LM head.
                launch_embed_lookup(embedding,mem.host_embed,prompt,w.res,w.state,16,stream);
                skip_head=true;engine->shadow(16,stream);skip_head=false;
                teacher_ids<<<1,16,0,stream>>>(state,prompt,buf->target);
                d::commit(state,buf->ids,buf->target,out,stream);
                CU(publish(this,state,stream));
            }else if(use_tree){
                launch_embed_lookup(embedding,mem.host_embed,buf->plan.ids,w.res,nullptr,16,stream);
                if(cfg.add_directions&&d_cvec_gate&&d_cvec_decode_scales)
                    fill_glimmer_tree_row_scales<<<1,1,0,stream>>>(d_cvec_gate,&buf->plan,d_cvec_decode_scales);
                active_head_tree=&buf->plan;
                engine->shadow(16,stream,true,false,&buf->plan);
                active_head_tree=nullptr;
                d::commit_tree(state,&buf->plan,buf->target,out,stream);
                engine->commit_tree(&state->committed_count,state->path_indices,&state->commit_k,stream);
            }else{
                CU(verify(this,state,buf->ids,buf->target,w.taps,stream));
                d::commit(state,buf->ids,buf->target,out,stream);
                CU(publish(this,state,stream));
            }
        }
        CU(cudaGetLastError());
        CU(cudaMemcpyAsync(host,out,sizeof(*out),cudaMemcpyDeviceToHost,stream));
        mark("end");
    }
    void reset(const vector<int>& ids,int tokens,string precision,string wire_name,int cached=0){
        use();
        if(head.l.ggml)mode=bf16;
        else if(precision=="a8")mode=int8;
        else if(precision=="mix")mode=mixed;
        else if(precision=="a16")mode=bf16;
        else if(precision=="qad")mode=qad;
        else throw std::runtime_error("bad precision");
        require(wire_name=="fp32"||wire_name=="bf16","bad wire");
        wire=wire_name=="bf16"?c::Wire::BF16:c::Wire::FP32;
        require(!sim||mode==mixed||head.l.ggml,"simulated TP requires mix");
        cfg.bucket=allocation;
        if(!teacher&&env("GLIMMER_BUCKETS",1))
            cfg.bucket=std::min(allocation,int(ids.size())+tokens+16);
        cfg.wide_a8=mode==mixed&&pp_rows=="a8";
        cfg.no_quant=mode==bf16;cfg.no_row_quant=mode==mixed||mode==bf16;
        engine=std::make_unique<t::Engine>(cfg,w,*this);
        d::State init{0,cached,0,tokens-1,0,0};
        CU(cudaMemcpy(state,&init,sizeof(init),cudaMemcpyHostToDevice));
        t::State target{cached,0,0,0};
        CU(cudaMemcpy(w.state,&target,sizeof(target),cudaMemcpyHostToDevice));
        if(cached)transfer(std::max(0,cached-d::W),cached,true);
        if(save)CU(cudaMemset(cache,0,5*sizeof(d::Cache)));
        CU(cudaMemcpy(prompt+cached,ids.data()+cached,(ids.size()-cached)*4,cudaMemcpyHostToDevice));
        CU(cudaDeviceSynchronize());
        pre.reset();early.reset();tail.reset();decode.reset();clear_trace();
    }
    template<class Fn> void capture(std::unique_ptr<Graph>& g,Fn fn){
        use();g=std::make_unique<Graph>();
        CU(g->capture(stream,[&](cudaStream_t){fn();return cudaGetLastError();}));
    }
    void sync(){use();CU(cudaStreamSynchronize(stream));}
    int anchor(){
        use();int v;
        CU(cudaMemcpy(&v,&state->anchor,4,cudaMemcpyDeviceToHost));return v;
    }
    void validate(int expected){
        use();t::State a;d::State b;
        CU(cudaMemcpy(&a,w.state,sizeof(a),cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(&b,state,sizeof(b),cudaMemcpyDeviceToHost));
        require(!a.error&&!a.pending&&a.pos==b.pos&&b.pos==expected,"commit state mismatch");
    }
};
#include "prefill_bench.cuh"
struct Case {
    string topology,mode,precision,wire,path;
    int tokens;
    vector<int> ids;
    int width=0,pp_tile=0;
    string pp_method;
    double temperature=0.0;
    uint64_t seed=0;
    void load(){
        require(tokens>=2&&tokens<=16384,"invalid output limit");
        require(topology=="1"||topology=="2"||topology=="4"||topology=="hybrid","invalid topology");
        require(mode=="serial"||mode=="graph"||(mode=="eager"&&topology=="1"),"invalid mode");
        std::ifstream f(path);require(bool(f),"missing prompt "+path);
        string text((std::istreambuf_iterator<char>(f)),{});
        for(char& c:text)if(c=='['||c==']'||c==',')c=' ';
        std::istringstream ss(text);int v;
        while(ss>>v){require(v>=0&&v<V,"invalid ID");ids.push_back(v);}
        require(ss.eof()&&!ids.empty()&&ids.size()+tokens+16<=262144,"invalid ID array");
    }
};
struct Session final : TokenStream {
    Mesh mesh;
    Control control_cfg;
    vector<std::unique_ptr<Rank>> ranks;
    Session(int n,int attention,const Weights& wt,const Weights& dr,int cap,const Control& control,
            const vector<int>& devices={},KvChoice requested_kv=KvChoice::Auto,
            DraftTreeMode tree_mode=kDefaultDraftTreeMode)
        :mesh(n,attention,devices),control_cfg(control){
        for(int r=0;r<n;r++)ranks.emplace_back(std::make_unique<Rank>(mesh,r,wt,dr,cap,control,requested_kv,tree_mode));
    }
    template<class F> void each(F fn){
        if(mesh.nr==1){ranks[0]->use();fn(*ranks[0]);return;}
        std::exception_ptr errors[4];
        int nr=mesh.nr;
        #pragma omp parallel for num_threads(nr) schedule(static,1)
        for(int i=0;i<nr;++i){
            try{ranks[i]->use();fn(*ranks[i]);}
            catch(...){errors[i]=std::current_exception();}
        }
        for(auto& e:errors)if(e)std::rethrow_exception(e);
    }
    void sync(){each([](Rank& r){r.sync();});}
    // Diagnostic capture only. Never insert host reads into a replay graph.
    template<class T> void dump(std::ofstream& f,const T *ptr,size_t n){
        vector<T> tmp(n);
        CU(cudaMemcpy(tmp.data(),ptr,sizeof(T)*n,cudaMemcpyDeviceToHost));
        f.write(reinterpret_cast<const char*>(tmp.data()),sizeof(T)*n);
    }
    bool cpu_embed_mode() const {
        for(const auto& r:ranks)if(!r->embedding.codes)return true;
        return false;
    }
    void set_bucket(Rank& r,int live){
        if(r.cfg.bucket==live)return;
        r.cfg.bucket=live;
        r.engine=std::make_unique<t::Engine>(r.cfg,r.w,r);
        r.clear_trace();
    }
    void force(const Case& test){
        require(test.mode=="graph","teacher requires graph");
        const bool cpu_embed=cpu_embed_mode();
        auto& r=*ranks.front();
        int total=int(test.ids.size())-1,begin=total-test.tokens;
        require(begin>=0,"expected prompt plus continuation IDs");
        auto ids=test.ids;
        int prompt=begin+1,width=r.batch;
        while(width>128&&width>prompt)width/=2;
        int first=width>128?prompt:0;
        ids.resize(first+(total-first+15)/16*16,200018);
        each([&](Rank& a){a.reset(ids,test.tokens,test.precision,test.wire);});
        std::filesystem::path name=std::filesystem::path(test.path).stem();
        std::string tag=test.precision;
        if(mesh.nr>1)tag+="_"+test.topology+"_"+test.wire;
        if(r.sim)tag+=std::to_string(r.sim)+"a"+std::to_string(r.sim_attn)+test.wire;
        std::ofstream dst(std::filesystem::path(getenv("GLIMMER_TEACHER"))/
                          (name.string()+"."+tag+".f32"),std::ios::binary);
        require(dst.good(),"teacher output directory");
        if(!cpu_embed){
            each([](Rank& a){
                a.capture(a.pre,[&]{a.prefill(16,false,false);});
                a.capture(a.decode,[&]{a.prefill(16,true,false);});
            });
        }
        std::vector<float> data(16*V);
        int written=0;
        auto write_rows=[&](int start,int count){
            each([&](Rank& a){
                int width=V/a.n;
                CU(cudaMemcpy2DAsync(data.data()+a.id*width,V*4,a.logits+start*width,width*4,
                                     width*4,count,cudaMemcpyDeviceToHost,a.stream));
                a.sync();
            });
            dst.write((char*)data.data(),count*V*4);
            written+=count;
        };
        if(first){
            // Mirror free prefill, including the final wide block on aligned
            // prompts. Causal shadow rows beyond prompt are never committed.
            int chunks=(prompt-1)/width,last=prompt-chunks*width;
            int pad=last>64&&last<128&&prompt+128-last<=std::min({d::W,r.allocation,int(ids.size())})
                    &&env("GLIMMER_PP_PAD",1)?128-last:0;
            int tail=last==width||pad?0:(last-1)/16;
            last-=16*tail;
            if(chunks&&!cpu_embed)each([&](Rank& a){a.capture(a.early,[&]{a.prefill(width,false,false);});});
            for(int i=0;i<chunks+tail;i++){
                each([&](Rank& a){
                    if(cpu_embed)a.prefill(i<chunks?width:16,false,false);
                    else CU((i<chunks?a.early:a.pre)->replay(a.stream));
                });
            }
            each([&](Rank& a){a.prefill(last+pad,true,false,pad);});
            write_rows(std::min(16,last)-1,1);
        }
        for(int i=first;i<total;i+=16){
            bool score=i+16>begin;
            each([&](Rank& a){
                if(cpu_embed)a.prefill(16,score,false);
                else CU((score?a.decode:a.pre)->replay(a.stream));
            });
            if(!score)continue;
            int start=std::max(0,begin-i);
            write_rows(start,std::min(16,total-i)-start);
        }
        dst.close();each([&](Rank& a){a.validate(ids.size());});mesh.verify();
        require(dst.good()&&written==test.tokens,"teacher output size");
        cout<<name<<" "<<tag<<" rows="<<written<<std::endl;
    }
    vector<int> previous;
    vector<uint16_t> previous_image;
    uint64_t previous_cvec_key=0;
    tundra::core::ReasoningGate stream_gate;
    int stream_max_tokens=0;
    int position=0;
    bool stopped=true;
    // Returns true whenever a speculative round of up to spec_window tokens could land on or cross
    // the deadline trigger, even if reasoning is currently closed and opens mid-round.
    static bool cvec_deadline_window_active(const tundra::core::ReasoningGate& gate,
                                            int max_new_tokens,int spec_window) noexcept {
        if(gate.deadline_in_progress())return true;
        if(!gate.enabled()||gate.active_alpha()==0.0f||gate.deadline_remaining()<=0||
           gate.telemetry().deadline_forced!=0)
            return false;
        const int64_t exit_len=static_cast<int64_t>(gate.exit_sequence_len());
        if(max_new_tokens<=0||exit_len<=0)return false;
        const int64_t trigger=(std::max)(static_cast<int64_t>(gate.deadline_remaining()),exit_len);
        const int64_t remaining=static_cast<int64_t>(max_new_tokens)-static_cast<int64_t>(gate.t_total());
        if(remaining<exit_len)return false;
        const int64_t before_trigger=(std::max<int64_t>)(0,remaining-trigger);
        return before_trigger<=static_cast<int64_t>((std::max)(spec_window,1));
    }
    void sync_gate_device(const tundra::core::ReasoningGate& gate){
        if(!control_cfg.additive)return;
        const auto snap=gate.snapshot();
        const float pf_scale=gate.current_scale(true);
        each([&](Rank& r){
            if(r.d_cvec_gate)CU(cudaMemcpyAsync(r.d_cvec_gate,&snap,sizeof(snap),cudaMemcpyHostToDevice,r.stream));
            if(r.d_cvec_prefill_scale)CU(cudaMemcpyAsync(r.d_cvec_prefill_scale,&pf_scale,sizeof(float),cudaMemcpyHostToDevice,r.stream));
        });
    }
    void configure_gate(tundra::core::ReasoningGate& gate,const Options* options,int max_new_tokens,
                        const vector<int>& prompt_ids,int prompt_len){
        if(!control_cfg.additive)return;
        bool on=true;
        float t_scale=control_cfg.target_scale;
        int t_start=control_cfg.t_start;
        tundra::core::CvecGateMode gmode=control_cfg.gate;
        int dline=control_cfg.deadline;
        if(options){
            if(options->has_cvec_enabled)on=options->cvec_enabled;
            if(options->has_cvec_scale)t_scale=options->cvec_scale;
            if(options->has_cvec_start)t_start=options->cvec_start;
            if(options->has_cvec_gate)tundra::core::parse_cvec_gate(options->cvec_gate,gmode);
            if(options->has_cvec_deadline)dline=options->cvec_deadline;
        }
        const bool sc_explicit=(options&&options->has_cvec_scale)||control_cfg.scale_explicit;
        float alpha=0.f;
        if(on){
            std::string aerr;
            if(!control_cfg.additive_data.compute_effective_alpha(t_scale,sc_explicit,alpha,aerr)){
                throw std::runtime_error(aerr);
            }
        }
        gate.configure(tundra::core::ReasoningDialect::MuseAtem,gmode,t_scale,alpha,t_start,dline,on,control_cfg.t_ramp);
        gate.apply_metadata_delimiters(control_cfg.additive_data);
        gate.reset(max_new_tokens);
        const auto tr=gate.ingest_prompt(prompt_ids.data(),size_t(prompt_len));
        gate.log_transition("muse-glimmer-sm86",tr,-1);
        sync_gate_device(gate);
    }
    void clear() override {
        stopped=true;
        previous.clear();
        previous_image.clear();
        previous_cvec_key=0;
    }
    int start(const vector<int>& ids,bool reuse) override {
        const int room=ranks.front()->allocation-int(ids.size())-16;
        require(!ids.empty()&&room>0,"Glimmer prompt exceeds context");
        stopped=true;
        Case test{std::to_string(mesh.nr),ranks.front()->cache?"graph":"serial",
                  "a16","fp32","modular",room,ids};
        Options options;
        options.reuse=reuse;
        int first=-1;
        stream_max_tokens=room;
        run(test,&options,&first);
        position=int(ids.size());
        stopped=room==1||first==200001||first==200008;
        return first;
    }
    void capture_round(Rank& r,int live,bool serial){
        r.cfg.bucket=live;
        r.engine=std::make_unique<t::Engine>(r.cfg,r.w,r);
        r.clear_trace();
        r.profiling=env("GLIMMER_PROFILE",0)>(r.id?1:0);
        r.capture(r.decode,[&]{r.round(serial);});
        r.profiling=false;
    }
    d::RoundOutput& result(){
        auto& a=*ranks[0]->host;
        for(auto& r:ranks){
            auto& b=*r->host;
            require(a.count>0&&a.count<=16&&a.count==b.count&&a.pos==b.pos&&
                   std::equal(a.emitted_ids,a.emitted_ids+a.count,b.emitted_ids),"TP result mismatch");
        }
        return a;
    }
    bool next(vector<int>& ids) override {
        if(stopped)return false;
        auto& root=*ranks.front();
        const bool serial=!root.cache;
        const bool near_deadline=control_cfg.additive&&cvec_deadline_window_active(stream_gate,stream_max_tokens,16);
        const bool step_serial=serial||near_deadline;
        const bool cpu_embed=cpu_embed_mode();
        const int need=position+(step_serial?1:16);
        if(need>root.cfg.bucket){
            require(need<=root.allocation,"decode capacity");
            const int next_bucket=(std::min)(root.allocation,((need+511)/512)*512);
            each([&](Rank& r){
                if(cpu_embed)set_bucket(r,next_bucket);
                else capture_round(r,next_bucket,serial);
            });
        }
        if(cpu_embed||near_deadline){
            each([&](Rank& r){r.round(step_serial,!serial&&near_deadline);});
        }else{
            each([](Rank& r){
                require(r.decode!=nullptr,"missing decode graph");
                CU(r.decode->replay(r.stream));
            });
        }
        sync();
        auto& a=result();
        if(control_cfg.additive){
            if(step_serial){
                int forced_tok=-1;
                bool just_trig=false;
                if(stream_gate.poll_deadline_token(forced_tok,just_trig)){
                    if(just_trig)stream_gate.log_deadline("muse-glimmer-sm86");
                    a.emitted_ids[0]=forced_tok;
                    a.count=1;
                    a.stop_flag=(stream_gate.t_total()+1>=stream_max_tokens||forced_tok==200001||forced_tok==200008);
                    each([&](Rank& r){
                        CU(cudaMemcpyAsync(&r.state->anchor,&forced_tok,sizeof(int),cudaMemcpyHostToDevice,r.stream));
                        r.sync();
                    });
                }
            }
            for(int k=0;k<a.count;++k){
                stream_gate.note_decode_step(false);
                const auto tr=stream_gate.on_generated_token(a.emitted_ids[k]);
                stream_gate.log_transition("muse-glimmer-sm86",tr,a.emitted_ids[k]);
            }
            sync_gate_device(stream_gate);
        }
        position+=a.count;
        stopped=a.stop_flag;
        ids.assign(a.emitted_ids,a.emitted_ids+a.count);
        if(stopped){
            if(control_cfg.additive)stream_gate.log_summary("muse-glimmer-sm86");
            mesh.verify();
        }
        return true;
    }
    void run(const Case& test,Options* options=nullptr,int* first_out=nullptr){
        bool resident=options!=nullptr;
        const bool drafts=ranks[0]->cache!=nullptr;
        const bool filtered_sampling=resident&&options->temperature>0&&
                                     (options->top_k>0||options->top_p<1.0||options->min_p>0.0);
        const bool gpu_gumbel=!filtered_sampling&&((resident&&options->temperature>0)||test.temperature>0.0);
        const double gumbel_temp=resident?options->temperature:test.temperature;
        const uint64_t gumbel_seed=resident?options->seed:test.seed;
        bool sampling=filtered_sampling;
        const char* audit=resident?getenv("GLIMMER_STDIO_LOGITS"):nullptr;
        bool directed=ranks.front()->directed;
        int p=int(test.ids.size())-(directed?test.tokens:0);
        tundra::core::ReasoningGate local_gate;
        tundra::core::ReasoningGate& gate=first_out?stream_gate:local_gate;
        configure_gate(gate,options,test.tokens,test.ids,p);
        const uint64_t req_cvec_key=control_cfg.additive?gate.cache_key(control_cfg.digest)
                                                        :(control_cfg.directions.empty()?0ULL:1ULL);
        int cached=0;
        if(resident&&options->reuse&&previous_cvec_key==req_cvec_key){
            int limit=std::min(previous.size(),test.ids.size()-1);
            while(cached<limit&&previous[cached]==test.ids[cached]){
                int token=test.ids[cached];
                if(token<0){
                    size_t offset=size_t(-1-token)*H;
                    if(std::memcmp(previous_image.data()+offset,options->image.data()+offset,H*2))break;
                }
                ++cached;
            }
        }
        require(!directed||(mesh.nr==1&&test.mode=="graph"&&!getenv("GLIMMER_TEACHER")&&
                int(test.ids.size())>test.tokens),"invalid acceptance replay");
        if(getenv("GLIMMER_TEACHER"))return force(test);
        require(!env("GLIMMER_PROFILE",0)||!env("GLIMMER_PP_PROFILE",0),"select one profiler");
        const bool cpu_embed=cpu_embed_mode();
        bool serial=test.mode=="serial",graph=(test.mode!="eager")&&!cpu_embed;
        int batch=ranks[0]->batch;
        if(!directed)batch=std::min(batch,test.width?test.width:env("GLIMMER_PP_LIMIT",batch));
        if(!test.pp_method.empty())each([&](Rank& r){
            require(batch>128,"method override needs wide batch");
            r.select_method(test.pp_method,test.pp_tile);
        });
        require(batch==16||batch==64||batch==128||batch==256||batch==512,"prefill limit");
        int suffix=p-cached;
        while(batch>128&&suffix<batch)batch/=2;
        int chunks=(suffix-1)/batch,last=suffix-chunks*batch;
        // For GGUF wide prefill, drain large ragged remainders (65..511 tokens, when last != batch)
        // using 256/128/64-row Tensor Core steps instead of up to 31 separate 16-row decode-width steps.
        std::vector<int> mid_steps;
        if(ranks[0]->head.l.ggml&&batch>64&&last!=batch&&!directed&&env("GLIMMER_PP_MID",1)){
            int rem=last;
            int sim_pos=cached+chunks*batch;
            int sim_saved=cached;
            for(int i=0;i<chunks;i++){
                int e=cached+(i+1)*batch;
                if(resident&&options->reuse&&e-sim_saved==d::W)sim_saved=e;
            }
            for(int w:{256,128,64}){
                while(w<batch&&rem>w){
                    if(resident&&options->reuse&&sim_pos+w-sim_saved>d::W)break;
                    mid_steps.push_back(w);
                    rem-=w;
                    sim_pos+=w;
                    if(resident&&options->reuse&&sim_pos-sim_saved==d::W)sim_saved=sim_pos;
                }
            }
            last=rem;
        }
        // Pack a short ragged tail into one causal 128-row block. Never
        // overwrite a live draft-ring slot by speculatively padding it.
        int pad=mid_steps.empty()&&batch>128&&last>64&&last<128&&p+128-last<=std::min(d::W,ranks[0]->allocation)
                &&env("GLIMMER_PP_PAD",1)?128-last:0;
        int tail=last==batch||pad?0:(last-1)/16;
        last-=16*tail;
        int early=(!resident&&!serial&&!getenv("GLIMMER_AUDIT")&&!env("GLIMMER_NO_DRAFT_SKIP",0))?std::max(0,(p-d::W)/batch):0;
        auto input=test.ids;
        if(pad)input.resize(input.size()+pad,200018);
        if(directed)input.resize(input.size()+16,200018);
        cerr<<"case "<<test.topology<<" "<<test.mode<<" "<<test.precision<<" "<<test.wire<<" "<<test.path<<" p="<<p<<"\n";
        double origin=now();
        each([&](Rank& r){
            r.collect_logits=sampling||audit;
            r.gpu_gumbel=gpu_gumbel;
            if(gpu_gumbel){
                GumbelParams gp{gumbel_seed,gumbel_temp};
                CU(cudaMemcpy(r.d_gumbel,&gp,sizeof(gp),cudaMemcpyHostToDevice));
            }
            r.reset(input,test.tokens,test.precision,test.wire,cached);
            r.image_mem.reset();
            r.image=nullptr;
            if(resident&&options->image_rows){
                r.image_mem=std::make_unique<Arena>();
                r.image=r.image_mem->alloc<B>(options->image.size());
                CU(cudaMemcpy(r.image,options->image.data(),options->image.size()*2,cudaMemcpyHostToDevice));
            }
        });
        // Compile only the partitions reachable in the current interval.
        // Shrinking the grid does not change split boundaries or cache indices.
        int limit=ranks[0]->cfg.bucket;
        auto bucket=[&](int need){
            if(!graph||directed||!env("GLIMMER_BUCKETS",1))return limit;
            return std::min(limit,need<=512?512:need<=1024?1024:need<=2048?2048:limit);
        };
        int live=first_out?std::min(limit,((p+16+511)/512)*512):bucket(p+16);
        auto capture_decode=[&](Rank& r){capture_round(r,live,serial);};
        // Empty splits still cost a CTA each. Follow a long prompt with a
        // growing grid instead of launching the final one for every chunk.
        const bool grow=ranks[0]->head.l.ggml&&graph&&limit>8192;
        auto level=[&](int need){
            if(!grow)return limit;
            int k=8192;
            while(k<need)k+=k/2;
            return std::min(limit,k);
        };
        int reach=level(cached+(chunks?batch:0)+16);
        auto capture_prompt=[&](Rank& r,int from){
            r.cfg.bucket=reach;
            r.engine=std::make_unique<t::Engine>(r.cfg,r.w,r);
            r.early.reset();r.pre.reset();r.tail.reset();
            if(from<early)r.capture(r.early,[&]{r.prefill(batch,false,false);});
            if(from<chunks&&chunks>early)r.capture(r.pre,[&]{r.prefill(batch,false,(resident&&drafts)||!serial);});
            if(tail)r.capture(r.tail,[&]{r.prefill(16,false,(resident&&drafts)||!serial);});
        };
        each([&](Rank& r){
            if(grow){
                capture_prompt(r,0);
                if(graph)capture_decode(r);
                return;
            }
            if(!cpu_embed){
                if(early)r.capture(r.early,[&]{r.prefill(batch,false,false);});
                if(chunks>early)r.capture(r.pre,[&]{r.prefill(batch,false,(resident&&drafts)||!serial);});
                if(tail)r.capture(r.tail,[&]{r.prefill(16,false,(resident&&drafts)||!serial);});
            }
            if(graph)capture_decode(r);
        });
        std::ofstream trace;
        if(const char* path=getenv("GLIMMER_AUDIT")){
            require(mesh.nr==1&&!serial,"draft audit needs a single draft rank");
            trace.exceptions(std::ios::badbit|std::ios::failbit);
            trace.open(std::filesystem::path(path)/(std::filesystem::path(test.path).stem().string()+".bin"),std::ios::binary);
        }
        auto capture_taps=[&]{
            if(trace.is_open()){
                sync();
                dump(trace,ranks.front()->w.taps,5*16*H);
            }
        };
        double begin=now();
        if(mesh.nr>1)cerr<<"captured; prefill "<<chunks<<" full chunks + "<<last<<" rows\n";
        // All supported widths divide the draft window. Copy each
        // complete window before the next chunk can wrap over it.
        int saved=cached;
        auto snapshot=[&](int end){
            // Synchronize all ranks before any blocking host copy.
            sync();
            each([&](Rank& r){r.transfer(saved,end,false);});
            saved=end;
        };
        int cur_pos=cached;
        for(int i=0;i<chunks;i++){
            cur_pos+=batch;
            if(grow&&cur_pos>reach){
                reach=level(cur_pos);
                sync();
                each([&](Rank& r){capture_prompt(r,i);});
            }
            if(cpu_embed){
                each([&](Rank& r){
                    if(i<early)r.prefill(batch,false,false);
                    else r.prefill(batch,false,(resident&&drafts)||!serial);
                });
            }else{
                each([&](Rank& r){CU((i<early?r.early:r.pre)->replay(r.stream));});
            }
            capture_taps();
            if(resident&&options->reuse&&cur_pos-saved==d::W)snapshot(cur_pos);
            if(i==0||i%8==7){sync();if(!i)mesh.verify();}
        }
        for(int mw:mid_steps){
            cur_pos+=mw;
            if(grow&&cur_pos>reach){
                reach=level(cur_pos);
                sync();
                each([&](Rank& r){set_bucket(r,reach);});
            }
            each([&](Rank& r){r.prefill(mw,false,(resident&&drafts)||!serial);});
            capture_taps();
            if(resident&&options->reuse&&cur_pos-saved==d::W)snapshot(cur_pos);
        }
        for(int i=0;i<tail;i++){
            cur_pos+=16;
            if(grow&&cur_pos>reach){
                reach=level(cur_pos);
                sync();
                each([&](Rank& r){capture_prompt(r,chunks+i);});
            }
            if(cpu_embed){
                each([&](Rank& r){r.prefill(16,false,(resident&&drafts)||!serial);});
            }else{
                each([&](Rank& r){CU(r.tail->replay(r.stream));});
            }
            capture_taps();
            if(resident&&options->reuse&&cur_pos-saved==d::W)snapshot(cur_pos);
        }
        sync();
        if(grow||(cpu_embed&&first_out))each([&](Rank& r){
            set_bucket(r,live);
        });
        each([&](Rank& r){
            r.profiling=!r.id&&env("GLIMMER_PP_PROFILE",0);
            r.mark("verify");r.prefill(last+pad,true,(resident&&drafts)||!serial,pad);
            // Short tails normally enter the draft ring only in the next
            // proposal. Materialize them even for a one-token response.
            if(resident&&drafts&&last+pad<=16)
                CU(d::append(r.model,r.ops,r.state,r.w.taps,r.cache,r.buf,r.stream));
            r.mark("end");
            if(r.profiling){r.sync();r.stages();r.clear_trace();}
            r.profiling=false;
        });
        sync();
        capture_taps();
        if(mesh.nr>1)cerr<<"prefill complete\n";
        if(resident&&options->reuse){
            snapshot(p);
            previous=test.ids;
            previous_image=std::move(options->image);
            previous_cvec_key=req_cvec_key;
        }else if(resident){
            previous.clear();
            previous_image.clear();
            previous_cvec_key=0;
        }
        int first=ranks[0]->anchor();
        each([&](Rank& r){require(r.anchor()==first,"TP anchor disagreement");});
        mesh.verify();
        if(first_out){
            if(control_cfg.additive){
                int forced_tok=-1;
                bool just_trig=false;
                if(gate.poll_deadline_token(forced_tok,just_trig)){
                    if(just_trig)gate.log_deadline("muse-glimmer-sm86");
                    first=forced_tok;
                    each([&](Rank& r){
                        CU(cudaMemcpyAsync(&r.state->anchor,&first,sizeof(int),cudaMemcpyHostToDevice,r.stream));
                        r.sync();
                    });
                }
                const auto tr=gate.on_generated_token(first);
                gate.log_transition("muse-glimmer-sm86",tr,first);
                sync_gate_device(gate);
            }
            *first_out=first;
            return;
        }
        double started=now();
        std::string path;
        if(const char *dir=ranks[0]->save){
            path=(std::filesystem::path(dir)/std::filesystem::path(test.path).stem()).string()
                 +"."+test.topology+"."+test.precision+"."+test.wire;
            if(test.width)path+="."+std::to_string(test.width)+test.pp_method+std::to_string(test.pp_tile);
            std::ofstream f(path+".f32",std::ios::binary);
            require(f.good(),"prefill save directory");
            for(auto& a:ranks){
                a->use();
                int width=V/a->n;
                dump(f,a->logits+(std::min(16,last)-1)*width,width);
            }
            f.close();require(f.good(),"prefill output");
        }
        vector<float> scores;
        auto select=[&](int row,int greedy_id){
            if(!sampling&&!(audit&&scores.empty()))return greedy_id;
            scores.resize(V);
            each([&](Rank& r){
                int width=V/r.n;
                CU(cudaMemcpy(scores.data()+r.id*width,r.logits+row*width,
                              width*sizeof(float),cudaMemcpyDeviceToHost));
            });
            if(audit&&!sampling){
                std::ofstream f(audit,std::ios::binary|std::ios::app);
                f.write(reinterpret_cast<char*>(scores.data()),V*sizeof(float));
                require(f.good(),"logit output");
            }
            if(!sampling)return greedy_id;
            int selected=options->sample(scores);
            each([&](Rank& r){
                CU(cudaMemcpyAsync(&r.state->anchor,&selected,sizeof(int),cudaMemcpyHostToDevice,r.stream));
                r.sync();
            });
            return selected;
        };
        auto emit=[&](const int* data,int count){
            if(!resident||!options->stream)return true;
            cout<<"{\"delta\":[";
            for(int i=0;i<count;i++)cout<<(i?",":"")<<data[i];
            cout<<"]}"<<std::endl;
            if(!options->feedback)return true;
            string reply;
            return std::getline(std::cin,reply)&&reply=="next";
        };
        auto set_anchor=[&](int forced){
            each([&](Rank& r){
                CU(cudaMemcpyAsync(&r.state->anchor,&forced,sizeof(int),cudaMemcpyHostToDevice,r.stream));
                r.sync();
            });
        };
        first=select(std::min(16,last)-1,first);
        if(control_cfg.additive){
            int forced_tok=-1;
            bool just_trig=false;
            if(gate.poll_deadline_token(forced_tok,just_trig)){
                if(just_trig)gate.log_deadline("muse-glimmer-sm86");
                first=forced_tok;
                set_anchor(first);
            }
            const auto tr=gate.on_generated_token(first);
            gate.log_transition("muse-glimmer-sm86",tr,first);
            sync_gate_device(gate);
        }
        vector<int> ids{first};int rounds=0;
        bool proceed=emit(&first,1);
        while(proceed&&int(ids.size())<test.tokens&&ids.back()!=200001&&ids.back()!=200008){
            const bool near_deadline=control_cfg.additive&&cvec_deadline_window_active(gate,test.tokens,16);
            const bool step_serial=serial||near_deadline;
            int need=p+int(ids.size())-1+(step_serial?1:16);
            if(need>live){
                live=bucket(need);
                require(live>=need,"decode capacity");
                if(graph)each(capture_decode);
                else each([&](Rank& r){set_bucket(r,live);});
            }
            each([&](Rank& r){
                if(graph&&!near_deadline)CU(r.decode->replay(r.stream));
                else r.round(step_serial,!serial&&near_deadline);
            });
            sync();
            if(!rounds&&!path.empty()&&!serial&&!env("GLIMMER_PP_NO_KV",0)){
                for(auto& r:ranks){
                    r->use();
                    std::ofstream f(path+"."+std::to_string(r->id)+".kv",std::ios::binary);
                    dump(f,r->cache,5);
                    f.close();require(f.good(),"draft KV output");
                }
            }
            if(!rounds&&trace.is_open()){
                auto &r=*ranks[0];
                dump(trace,r.cache,5);
                dump(trace,r.buf,1);
                trace.close();
            }
            if(!ranks[0]->trace.empty())ranks[0]->stages();
            auto& a=result();
            if(sampling)a.emitted_ids[0]=select(0,a.emitted_ids[0]);
            if(control_cfg.additive){
                if(step_serial){
                    int forced_tok=-1;
                    bool just_trig=false;
                    if(gate.poll_deadline_token(forced_tok,just_trig)){
                        if(just_trig)gate.log_deadline("muse-glimmer-sm86");
                        a.emitted_ids[0]=forced_tok;
                        a.count=1;
                        a.stop_flag=(int(ids.size())+1>=test.tokens||forced_tok==200001||forced_tok==200008);
                        set_anchor(forced_tok);
                    }
                }
                for(int k=0;k<a.count;++k){
                    gate.note_decode_step(false);
                    const auto tr=gate.on_generated_token(a.emitted_ids[k]);
                    gate.log_transition("muse-glimmer-sm86",tr,a.emitted_ids[k]);
                }
                sync_gate_device(gate);
            }
            ids.insert(ids.end(),a.emitted_ids,a.emitted_ids+a.count);
            proceed=emit(a.emitted_ids,a.count);
            ++rounds;if(!sampling&&!near_deadline&&a.stop_flag)break;
        }
        if(control_cfg.additive)gate.log_summary("muse-glimmer-sm86");
        double end=now();
        each([&](Rank& r){r.validate(p+ids.size()-1);});mesh.verify();
        if(directed){
            require(int(ids.size())==test.tokens&&std::equal(ids.begin(),ids.end(),test.ids.begin()+p),
                    "wrong teacher continuation");
            cout<<"acceptance-only "<<test.path<<" steps="<<rounds<<" n="<<ids.size()
                <<" tau="<<double(ids.size()-1)/rounds<<std::endl;
            return;
        }
        double sec=end-started;
        cout<<"{\"tp\":\""<<test.topology<<"\",\"mode\":\""<<test.mode<<"\",\"draft_tree\":\""<<draft_tree_name(ranks[0]->draft_tree_mode)
            <<"\",\"precision\":\""<<test.precision
            <<"\",\"wire\":\""<<test.wire<<"\",\"prompt\":\""<<std::filesystem::path(test.path).filename().string()
            <<"\",\"n\":"<<p<<",\"cached_tokens\":"<<cached<<",\"draft_tp\":"<<ranks[0]->dp<<",\"prefill\":"<<batch<<",\"pp_s\":"<<(started-begin)<<",\"setup_s\":"<<(begin-origin)<<",\"wall_s\":"<<(end-origin)<<",\"seconds\":"<<sec
            <<",\"tok_s\":"<<(sec>0?(ids.size()-1)/sec:0)<<",\"rounds\":"<<rounds<<",\"tau\":"<<double(ids.size()-1)/std::max(rounds,1)
            <<",\"ms\":"<<sec*1000/std::max(rounds,1)<<",\"ids\":[";
        for(size_t i=0;i<ids.size();++i)cout<<(i?",":"")<<ids[i];
        cout<<"]}"<<std::endl;
    }
};
}
static void glimmer_setenv(const char* name,const char* value,int overwrite){
#ifdef _WIN32
    if(!overwrite&&getenv(name))return;
    _putenv_s(name,value);
#else
    setenv(name,value,overwrite);
#endif
}
#ifdef GLIMMER_GGUF
static size_t rank_weight_bytes(const Weights& wt,const Weights& dr,int id,int nr,int na,int dp,bool gpu_embed){
    size_t total=0;
    const int ar=id%na,q=4096/na,kv=na==1?256:128,ff=I/nr,kr=ar*2/na;
    const auto& emb=wt.matrices().at("model.language_model.embed_tokens");
    if(emb.ggml==30||emb.ggml==12){
        if(gpu_embed)total+=size_t(embed_table_bytes(emb.n,emb.k,emb.ggml));
    }else{
        total+=matrix_slice_gpu_bytes(emb,{0,emb.n,0,emb.k});
    }
    total+=matrix_slice_gpu_bytes(wt.matrices().at("lm_head"),{id*(V/nr),V/nr,0,H});
    // Count only tensors explicitly uploaded by Rank::Rank() via mem.tensor(); wt.views()
    // also contains raw safetensors weight/vision views on packed-INT4 checkpoints.
    total+=wt.at("model.language_model.norm.weight").bytes;
    for(int j=0;j<52;++j){
        const string root="model.language_model.layers."+std::to_string(j)+".";
        auto add=[&](const char* p,Slice s){
            total+=matrix_slice_gpu_bytes(wt.matrices().at(root+p+"_proj"),s);
        };
        add("self_attn.q",{ar*q,q,0,H});
        add("self_attn.gate",{ar*q,q,0,H});
        add("self_attn.k",{kr*128,kv,0,H});
        add("self_attn.v",{kr*128,kv,0,H});
        add("self_attn.o",{0,H,ar*q,q});
        add("mlp.gate",{id*ff,ff,0,H});
        add("mlp.up",{id*ff,ff,0,H});
        add("mlp.down",{0,H,id*ff,ff});
        for(const char* n:{"input","post_attention","pre_feedforward","post_feedforward"})
            total+=wt.at(root+string(n)+"_layernorm.weight").bytes;
    }
    if(!dr.matrices().empty()){
        total+=dr.at("hidden_norm.weight").bytes+dr.at("norm.weight").bytes;
        total+=dr.at("candidate_selector.hidden_projection.weight").bytes
              +dr.at("candidate_selector.predecessor_codebook").bytes
              +dr.at("candidate_selector.successor_codebook").bytes;
        for(int j=0;j<5;++j){
            const string root="layers."+std::to_string(j)+".";
            for(const char* n:{"input_layernorm","post_attention_layernorm","self_attn.q_norm","self_attn.k_norm"})
                total+=dr.at(root+string(n)+".weight").bytes;
            for(const char* c:{"attention_conv","mlp_conv"}){
                total+=dr.at(root+string(c)+".kernel_projection.weight").bytes;
                total+=dr.at(root+string(c)+".base_kernel").bytes;
            }
        }
        for(const auto& [k,v]:dr.matrices()){
            Slice s{0,v.n,0,v.k};
            if(dp>1&&k!="fc"){
                if(k.find(".o_proj")!=string::npos||k.find(".down_proj")!=string::npos)
                    s={0,v.n,(id%2)*(v.k/2),v.k/2};
                else
                    s={(id%2)*(v.n/2),v.n/2,0,v.k};
            }
            total+=matrix_slice_gpu_bytes(v,s);
        }
    }
    return total;
}

// Pick the best global KV and prefill width that keep the heaviest rank of every
// requested topology below 96% of the budget.
KvChoice fit_memory(const Weights& wt,const Weights& dr,int devices,int& capacity,const vector<Case>& tests,double budget,
                    bool allow_step_down=false,KvChoice requested_kv=KvChoice::Auto,bool gguf_tiles=true){
    vector<std::pair<int,int>> topos;
    auto push_topo=[&](int nr,int na){
        for(const auto& p:topos)if(p.first==nr&&p.second==na)return;
        topos.push_back({nr,na});
    };
    int max_devices=std::max(1,devices);
    for(const auto& t:tests){
        const bool hybrid=(t.topology=="hybrid");
        const int nr=hybrid?4:std::stoi(t.topology);
        const int na=hybrid?2:nr;
        max_devices=std::max(max_devices,nr);
        push_topo(nr,na);
    }
    if(topos.empty())push_topo(max_devices,max_devices);
    // Every rank must fit, including on a partially occupied second GPU.
    int original=0;
    CU(cudaGetDevice(&original));
    for(int device=0;device<max_devices;++device){
        CU(cudaSetDevice(device));
        size_t available,total;
        CU(cudaMemGetInfo(&available,&total));
        if(!budget||available/1048576.<budget)budget=available/1048576.;
    }
    CU(cudaSetDevice(original));

    int forced_batch=0;
    if(const char* ep=getenv("GLIMMER_PREFILL");ep&&*ep){
        int parsed=0;
        if(!parse_ubatch(ep,parsed))
            throw InvalidArgExit2("invalid GLIMMER_PREFILL value '"+string(ep)+"' (expected 16, 64, 128, 256, or 512)");
        forced_batch=parsed;
    }
    const bool gpu_embed=env("GLIMMER_GPU_EMBED",0)!=0;
    vector<FitMemoryInput> inputs;
    inputs.reserve(topos.size());
    for(const auto& [nr,na]:topos){
        const int dp=(nr==1)?1:env("GLIMMER_DRAFT_TP",1);
        require(dp==1||dp==2,"invalid draft TP");
        size_t max_rank_w=0;
        for(int id=0;id<nr;++id){
            max_rank_w=std::max(max_rank_w,rank_weight_bytes(wt,dr,id,nr,na,dp,gpu_embed));
        }
        FitMemoryInput in;
        in.budget_mib=budget;
        in.rank_weights_bytes=double(max_rank_w);
        in.devices=nr;
        in.attention_tp=na;
        in.requested_capacity=capacity;
        in.forced_batch=forced_batch;
        in.has_draft=!dr.matrices().empty();
        in.allow_step_down=allow_step_down;
        in.gguf_tiles=gguf_tiles;
        in.requested_kv=requested_kv;
        inputs.push_back(in);
    }
    const FitMemoryPlan plan=plan_gguf_memory_multi(inputs);
    if(!plan.ok)throw std::runtime_error(plan.error);
    capacity=plan.capacity;
    glimmer_setenv("GLIMMER_KV",kv_choice_name(plan.choice),1);
    glimmer_setenv("GLIMMER_PREFILL",std::to_string(plan.batch).c_str(),0);
    cerr<<"vram budget "<<int(budget)<<" MiB: context "<<capacity<<", global KV "<<kv_choice_name(plan.choice)
        <<" ("<<int(plan.kv_mib+0.5)<<" MiB/rank: global "<<int(plan.global_kv_mib+0.5)
        <<" + local "<<int(plan.local_kv_mib+0.5)<<"), prefill "<<plan.batch
        <<" (ubatch="<<plan.batch<<"), compute_scratch "<<int(plan.compute_scratch_mib+0.5)<<" MiB"
        <<", estimated "<<int(plan.estimated_mib)<<" MiB\n";
    return plan.choice;
}
#endif
std::unique_ptr<glimmer::TokenStream> glimmer::open_stream(const string& model,const string& draft,
        const vector<int>& devices,int attention,const Control& control,void* user,ResidualHook residual,
        int capacity){
    const int n=int(devices.size());
    require((n==1||n==2||n==4)&&(attention==1||attention==2||attention==4)&&attention<=n,"bad rank group");
    require(!getenv("GLIMMER_TEACHER")&&!getenv("GLIMMER_AUDIT")&&!getenv("GLIMMER_PP_SAVE")
            &&!env("GLIMMER_REPLAY_ACCEPTANCE",0),"disable diagnostics for modular sessions");
    auto kv_res=resolve_kv_choice(nullptr,getenv("TUNDRA_KV_TYPE"),getenv("STRATA_KV_TYPE"),getenv("GLIMMER_KV"));
    require(kv_res.ok,"invalid "+kv_res.source+" value '"+kv_res.bad_value+"'; supported: "+string(kKvSupportedList));
    DraftTreeMode tree_mode=kDefaultDraftTreeMode;
    if(const char* dt=getenv("GLIMMER_DRAFT_TREE");dt&&*dt)
        require(parse_draft_tree(dt,tree_mode),"invalid GLIMMER_DRAFT_TREE value '"+string(dt)+"' (expected pastree or chain)");
    Weights wt(model,false);
    Weights dr=draft.empty()?Weights{}:Weights(draft,true);
    int cap=capacity>0?std::min(capacity,262144):262144;
    auto session=std::make_unique<Session>(n,attention,wt,dr,cap,control,devices,kv_res.choice,tree_mode);
    for(auto& rank:session->ranks){rank->cfg.user=user;rank->cfg.residual=residual;}
    return session;
}

int glimmer::runner_main(int argc,char** argv){
    try{
        auto setting=[](const char* name,const char* fallback){
            return string(getenv(name)?getenv(name):fallback);
        };
        string path=setting("GLIMMER_CVEC",""),scale=setting("GLIMMER_CVEC_SCALE","1.0");
        string layers=setting("GLIMMER_CVEC_LAYERS","1:51");
        string cvec_start=setting("GLIMMER_CVEC_START","1024");
        string cvec_gate=setting("GLIMMER_CVEC_GATE","think");
        string cvec_deadline=setting("GLIMMER_CVEC_DEADLINE","0");
        bool scale_explicit=(getenv("GLIMMER_CVEC_SCALE")!=nullptr);
        bool layers_explicit=(getenv("GLIMMER_CVEC_LAYERS")!=nullptr);
        bool start_explicit=(getenv("GLIMMER_CVEC_START")!=nullptr);
        bool gate_explicit=(getenv("GLIMMER_CVEC_GATE")!=nullptr);
        bool deadline_explicit=(getenv("GLIMMER_CVEC_DEADLINE")!=nullptr);
        string gguf_path,draft_path,cli_kv,cli_kv_flag="--kv-type";
        bool has_cli_kv=false;
        DraftTreeMode draft_tree_mode=kDefaultDraftTreeMode;
        bool has_cli_draft_tree=false;
        double cli_temperature=0.0;
        uint64_t cli_seed=0;
        bool serve=false,no_draft=false,vision=true,reuse=true,explicit_devices=false,explicit_capacity=false;
        double budget=0; // MiB for the whole process on each GPU
        int devices=1,capacity=262144;
        int pos=1;
        for(int i=1;i<argc;i++){
            string key=argv[i];
            if(key=="--serve-stdio")serve=true;
            else if(key=="--no-vision")vision=false;
            else if(key=="--no-prompt-cache")reuse=false;
            else if(key=="--prompt-cache"){
                require(++i<argc,"missing --prompt-cache value");
                reuse=std::stoi(argv[i])!=0;
            }else if(key=="--kv-type"||key=="--kv"){
                if(++i>=argc)throw InvalidArgExit2("missing "+key+" value; supported: "+string(kKvSupportedList));
                cli_kv_flag=key;
                cli_kv=argv[i];
                if(cli_kv.empty())throw InvalidArgExit2("missing "+key+" value; supported: "+string(kKvSupportedList));
                has_cli_kv=true;
            }else if(key.rfind("--kv-type=",0)==0||key.rfind("--kv=",0)==0){
                const size_t eq=key.find('=');
                cli_kv_flag=key.substr(0,eq);
                cli_kv=key.substr(eq+1);
                if(cli_kv.empty())throw InvalidArgExit2("missing "+cli_kv_flag+" value; supported: "+string(kKvSupportedList));
                has_cli_kv=true;
            }
#ifdef GLIMMER_GGUF
            else if(key=="--gguf"||key=="--draft-gguf"){
                require(++i<argc&&std::filesystem::path(argv[i]).extension()==".gguf","expected .gguf path");
                (key=="--gguf"?gguf_path:draft_path)=argv[i];
            }else if(key=="--no-draft")no_draft=true;
            else if(key=="--vram-budget"){
                require(++i<argc,"missing --vram-budget value");
                size_t used=0;
                budget=std::stod(argv[i],&used);
                string unit=argv[i]+used;
                require(budget>0&&(unit=="G"||unit=="M"),"--vram-budget takes a size such as 12G or 11800M");
                if(unit=="G")budget*=1024;
            }else if(key=="--gpu-embed")glimmer_setenv("GLIMMER_GPU_EMBED","1",1);
#endif
            else if(key=="--draft-tree"){
                if(++i>=argc||!*argv[i])throw InvalidArgExit2("missing --draft-tree value (expected pastree or chain)");
                if(!parse_draft_tree(argv[i],draft_tree_mode))
                    throw InvalidArgExit2("invalid --draft-tree value '"+string(argv[i])+"' (expected pastree or chain)");
                has_cli_draft_tree=true;
            }else if(key.rfind("--draft-tree=",0)==0){
                const string val=key.substr(13);
                if(!parse_draft_tree(val.c_str(),draft_tree_mode))
                    throw InvalidArgExit2("invalid --draft-tree value '"+val+"' (expected pastree or chain)");
                has_cli_draft_tree=true;
            }else if(key=="--temperature"||key.rfind("--temperature=",0)==0){
                const string val=(key=="--temperature")?((++i<argc)?string(argv[i]):string{}):key.substr(14);
                if(val.empty())throw InvalidArgExit2("missing --temperature value");
                size_t used=0;
                double tv=0.0;
                try{tv=std::stod(val,&used);}
                catch(const std::exception&){
                    throw InvalidArgExit2("invalid --temperature value '"+val+"' (expected [0, 2])");
                }
                if(used!=val.size()||!std::isfinite(tv)||tv<0.0||tv>2.0)
                    throw InvalidArgExit2("invalid --temperature value '"+val+"' (expected [0, 2])");
                cli_temperature=tv;
            }else if(key=="--seed"||key.rfind("--seed=",0)==0){
                const string val=(key=="--seed")?((++i<argc)?string(argv[i]):string{}):key.substr(7);
                if(val.empty())throw InvalidArgExit2("missing --seed value");
                if(!std::isdigit(static_cast<unsigned char>(val[0])))
                    throw InvalidArgExit2("invalid --seed value '"+val+"'");
                size_t used=0;
                try{cli_seed=std::stoull(val,&used);}
                catch(const std::exception&){
                    throw InvalidArgExit2("invalid --seed value '"+val+"'");
                }
                if(used!=val.size())throw InvalidArgExit2("invalid --seed value '"+val+"'");
            }else if(key=="--ubatch"){
                if(++i>=argc)throw InvalidArgExit2("missing --ubatch value (expected 16, 64, 128, 256, or 512)");
                int ub=0;
                if(!parse_ubatch(argv[i],ub))
                    throw InvalidArgExit2("invalid --ubatch value '"+string(argv[i])+"' (expected 16, 64, 128, 256, or 512)");
                glimmer_setenv("GLIMMER_PREFILL",std::to_string(ub).c_str(),1);
            }else if(key.rfind("--ubatch=",0)==0){
                const string val=key.substr(9);
                int ub=0;
                if(!parse_ubatch(val.c_str(),ub))
                    throw InvalidArgExit2("invalid --ubatch value '"+val+"' (expected 16, 64, 128, 256, or 512)");
                glimmer_setenv("GLIMMER_PREFILL",std::to_string(ub).c_str(),1);
            }else if(key=="--gpus"||key=="--tensor-degree"||key=="--capacity"||key=="--max-context"||key=="--max-ctx"){
                require(++i<argc,"missing "+key+" value");
                size_t used=0;
                int value=std::stoi(argv[i],&used);
                require(used==strlen(argv[i]),"invalid "+key);
                if(key=="--gpus"||key=="--tensor-degree"){
                    devices=value;
                    if(key=="--tensor-degree") {
                        require(value==1||value==2||value==4,"invalid tensor degree");
                        explicit_devices=true;
                    }
                }else{
                    capacity=value;
                    explicit_capacity=true;
                }
            }else if(key=="--cvec"||key=="--cvec-scale"||key=="--cvec-layers"||
                     key=="--cvec-start"||key=="--cvec-gate"||key=="--cvec-deadline"){
                if(++i>=argc || !*argv[i])throw InvalidArgExit2("missing "+key+" value");
                if(key=="--cvec")path=argv[i];
                else if(key=="--cvec-scale"){scale=argv[i];scale_explicit=true;}
                else if(key=="--cvec-layers"){layers=argv[i];layers_explicit=true;}
                else if(key=="--cvec-start"){cvec_start=argv[i];start_explicit=true;}
                else if(key=="--cvec-gate"){cvec_gate=argv[i];gate_explicit=true;}
                else if(key=="--cvec-deadline"){cvec_deadline=argv[i];deadline_explicit=true;}
            }else argv[pos++]=argv[i];
        }
        argc=pos;
        if(!has_cli_draft_tree){
            if(const char* dt=getenv("GLIMMER_DRAFT_TREE");dt&&*dt){
                if(!parse_draft_tree(dt,draft_tree_mode))
                    throw InvalidArgExit2("invalid GLIMMER_DRAFT_TREE value '"+string(dt)+"' (expected pastree or chain)");
            }
        }
        const auto kv_res=resolve_kv_choice(has_cli_kv?cli_kv.c_str():nullptr,
                                            getenv("TUNDRA_KV_TYPE"),
                                            getenv("STRATA_KV_TYPE"),
                                            getenv("GLIMMER_KV"),
                                            cli_kv_flag.c_str());
        if(!kv_res.ok){
            throw InvalidArgExit2("unknown "+kv_res.source+" value '"+kv_res.bad_value+
                                  "'; supported: "+string(kKvSupportedList));
        }
        Control control;
        try {
            control.load(path,scale,scale_explicit,layers,layers_explicit,
                         cvec_start,start_explicit,cvec_gate,cvec_deadline,deadline_explicit,gate_explicit);
        } catch(const std::exception& e) {
            throw InvalidArgExit2(e.what());
        }
        if(serve?argc!=2:(argc!=3&&argc!=8)){
            cerr<<"strata-glimmer-sm86 MODEL_ROOT PLAN.txt | MODEL_ROOT 1|2|4|hybrid serial|graph|eager a8|mix|qad|a16 fp32|bf16 TOKENS IDS.json\n"
                <<"strata-glimmer-sm86 MODEL_ROOT --serve-stdio [--gpus 1|2|4] [--capacity N]\n"
                <<"GGUF: --gguf FILE [--draft-gguf FILE | --no-draft] [--draft-tree pastree|chain] [--max-ctx N] [--kv-type|--kv auto|fp16|bf16|fp8|q8|q4] [--vram-budget 12G] [--ubatch 16|64|128|256|512]\n"
                <<"Options: [--temperature T] [--seed S] [--cvec FILE.gguf] [--cvec-scale S] [--cvec-layers FIRST:LAST] [--cvec-start N] [--cvec-gate think|always] [--cvec-deadline N]\n";
            return 2;
        }
        vector<Case> tests;int cap=32;
        if(serve){
            require(devices==1||devices==2||devices==4,"invalid device count");
            require(capacity>=32&&capacity<=262144,
                    "capacity must be in [32,262144]");
            require(!getenv("GLIMMER_TEACHER")&&!getenv("GLIMMER_AUDIT")&&!getenv("GLIMMER_PP_SAVE")
                    &&!env("GLIMMER_REPLAY_ACCEPTANCE",0),"disable diagnostics for stdio");
            if(devices>1)glimmer_setenv("GLIMMER_DRAFT_TP","2",0);
        }else if(argc==3){
            std::ifstream f(argv[2]);string line;
            while(std::getline(f,line)){
                if(line.empty()||line[0]=='#')continue;
                Case row;std::istringstream ss(line);
                require(bool(ss>>row.topology>>row.mode>>row.precision>>row.wire>>row.tokens>>row.path),"bad plan row");
                // Optional per-case width, method and tile for same-session A/B sweeps.
                if(ss>>row.width)ss>>row.pp_method>>row.pp_tile;
                tests.push_back(row);
            }
        }else tests.push_back({argv[2],argv[3],argv[4],argv[5],argv[7],std::stoi(argv[6])});
        require(serve||!tests.empty(),"no tests");
        for(auto& t:tests){
            if(no_draft)t.mode="serial";
            if(explicit_devices)t.topology=std::to_string(devices);
            t.temperature=cli_temperature;
            t.seed=cli_seed;
            t.load();cap=std::max(cap,int(t.ids.size())+t.tokens+16);
        }
        double started=now();
        bool need_draft=(serve&&!no_draft)||std::any_of(tests.begin(),tests.end(),[](const Case& t){
            return t.mode!="serial"&&!getenv("GLIMMER_TEACHER");
        });
        Weights wt(gguf_path.empty()?string(argv[1])+"/packed-int4":gguf_path,false);
        Weights dr=need_draft?Weights(draft_path.empty()?string(argv[1])+"/packed-int4-assistant":draft_path,true):Weights{};
        if(!gguf_path.empty())for(auto& t:tests)t.precision="a16";
        cerr<<"verified weights in "<<now()-started<<" s\n";
        KvChoice active_kv=kv_res.choice;
#ifdef GLIMMER_GGUF
        const bool is_gguf=!gguf_path.empty();
        const bool auto_fit=serve&&is_gguf&&kv_res.choice==KvChoice::Auto;
        const bool explicit_auto=(kv_res.source!="default"&&kv_res.choice==KvChoice::Auto);
        if(budget>0||auto_fit||explicit_auto){
            int& target_cap=serve?capacity:cap;
            active_kv=fit_memory(wt,dr,serve?devices:0,target_cap,tests,budget,
                                 serve&&!explicit_capacity,active_kv,is_gguf);
        }
#endif
        if(serve){
            Session session(devices,devices,wt,dr,capacity,control,{},active_kv,draft_tree_mode);
            const auto& r0=*session.ranks[0];
            const int kv_mib=int(double(r0.kv_bytes)/1048576.0+0.5);
            const int scratch_mib=int(double(r0.compute_scratch_bytes)/1048576.0+0.5);
            const int emb_vram_mib=int(double(r0.mem.embed_vram_bytes)/1048576.0+0.5);
            cout<<"{\"ready\":true,\"capacity\":"<<capacity
                <<",\"draft_tree\":\""<<draft_tree_name(r0.draft_tree_mode)
                <<"\",\"kv_type\":\""<<kv_choice_name(r0.kv_choice)
                <<"\",\"kv_vram_mib\":"<<kv_mib
                <<",\"ubatch\":"<<r0.batch
                <<",\"compute_scratch_mib\":"<<scratch_mib
                <<",\"embed_type\":\""<<embed_qtype_name(r0.mem.embed_qtype)
                <<"\",\"embed_vram_mib\":"<<emb_vram_mib<<"}"<<std::endl;
            string line;
            while(std::getline(std::cin,line)){
                if(line=="QUIT")break;
                Case request{std::to_string(devices),"graph",!gguf_path.empty()?"a16":devices==1?"a8":"mix",
                             devices==1?"fp32":"bf16","stdio",0};
                Options options;
                if(!parse_request(line,capacity,V,request.ids,request.tokens,&options)){
                    cout<<"{\"error\":\"invalid ids, output budget, capacity or sampling options\"}"<<std::endl;
                    continue;
                }
                if(!reuse)options.reuse=false;
                if(options.image_rows&&!vision){
                    cout<<"{\"error\":\"vision is disabled\"}"<<std::endl;
                    continue;
                }
                if(options.image_rows){
                    // Acknowledge only validated requests before reading binary
                    // data so rejected requests cannot desynchronize the pipe.
                    options.image.resize(size_t(options.image_rows)*H);
                    size_t bytes=options.image.size()*2;
                    cout<<"{\"image_bytes\":"<<bytes<<"}"<<std::endl;
                    if(!std::cin.read(reinterpret_cast<char*>(options.image.data()),bytes))break;
                }
                const bool filtered_sampling=options.temperature>0&&
                                             (options.top_k>0||options.top_p<1.0||options.min_p>0.0);
                if(filtered_sampling||no_draft)request.mode="serial";
                session.run(request,&options);
            }
            return 0;
        }
        string prev;std::unique_ptr<Session> active;
        for(auto& t:tests){
            if(prev!=t.topology){
                active.reset();double load=now();
                bool hybrid=t.topology=="hybrid";
                const int n=hybrid?4:std::stoi(t.topology);
                active=std::make_unique<Session>(n,hybrid?2:n,wt,dr,cap,control,vector<int>{},active_kv,draft_tree_mode);
                cerr<<"load "<<now()-load<<" s\n";prev=t.topology;
            }
            if(env("GLIMMER_PP_BENCH",0)){bench_wide(*active->ranks[0]);return 0;}
            active->run(t);
        }
        return 0;
    }catch(const InvalidArgExit2& e){cerr<<"FAIL "<<e.what()<<"\n";return 2;}
    catch(const std::exception& e){cerr<<"FAIL "<<e.what()<<"\n";return 1;}
}
