// Thin C ABI: packed ggml weights in, owned FP32 output supplied by Python out.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include <windows.h>
#include <intrin.h>
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"

#define LF_API extern "C" __declspec(dllexport)
extern "C" {
void quantize_row_q8_K_ref(const float *, block_q8_K *, int64_t);
void ggml_vec_dot_q4_K_q8_K_generic(int,float*,size_t,const void*,size_t,const void*,size_t,int);
void ggml_vec_dot_q6_K_q8_K_generic(int,float*,size_t,const void*,size_t,const void*,size_t,int);
void lf_avx2_q4_K(int,float*,size_t,const void*,size_t,const void*,size_t,int);
void lf_avx2_q6_K(int,float*,size_t,const void*,size_t,const void*,size_t,int);
}
static_assert(sizeof(block_q4_K)==144 && sizeof(block_q6_K)==210 && sizeof(block_q8_K)==292,"Pinned packed ABI changed");
using Dot = void(*)(int,float*,size_t,const void*,size_t,const void*,size_t,int);
struct Projection { const uint8_t * data; uint64_t bytes; int32_t type; int32_t rows; int32_t cols; };
struct Cancel { std::atomic<bool> stop{false}; };

static bool avx2_ready() {
    int regs[4]; __cpuid(regs,0); if(regs[0]<7) return false;
    __cpuid(regs,1);
    // Require AVX, OSXSAVE, FMA, F16C; XCR0 must save SSE and AVX state.
    const uint32_t flags=(1u<<28)|(1u<<27)|(1u<<12)|(1u<<29);
    if((uint32_t(regs[2])&flags)!=flags) return false;
    uint32_t xcr_low=0,xcr_high=0; __asm__ volatile("xgetbv" : "=a"(xcr_low), "=d"(xcr_high) : "c"(0));
    if((xcr_low&6)!=6) return false;
    __cpuidex(regs,7,0); return (uint32_t(regs[1])&(1u<<5))!=0;
}

class Pool {
    std::vector<std::thread> threads;
    std::mutex mutex;
    std::condition_variable changed, complete;
    uint64_t generation=0;
    bool closing=false;
    size_t remaining=0, initialized=0, count=0;
    std::atomic<size_t> next{0};
    std::function<void(size_t)> task;
    Cancel * cancel=nullptr;
public:
    std::vector<GROUP_AFFINITY> affinities;
    explicit Pool(size_t workers):affinities(workers) {
        try {
            for(size_t id=0; id<workers; ++id) threads.emplace_back([this,id]{
                uint64_t observed=0;
                std::unique_lock<std::mutex> lock(mutex);
                GetThreadGroupAffinity(GetCurrentThread(),&affinities[id]);
                ++initialized; complete.notify_all();
                while(true) {
                    changed.wait(lock,[&]{return closing || generation!=observed;});
                    if(closing) return;
                    observed=generation;
                    lock.unlock();
                    while(!(cancel && cancel->stop.load(std::memory_order_relaxed))) {
                        const size_t start=next.fetch_add(16,std::memory_order_relaxed);
                        if(start>=count) break;
                        for(size_t i=start; i<std::min(start+16,count); ++i) {
                            if(cancel && cancel->stop.load(std::memory_order_relaxed)) break;
                            task(i);
                        }
                    }
                    lock.lock();
                    if(--remaining==0) complete.notify_all();
                }
            });
            std::unique_lock<std::mutex> lock(mutex);
            complete.wait(lock,[&]{return initialized==workers;});
        } catch(...) { close(); throw; }
    }
    void run(size_t items, std::function<void(size_t)> fn, Cancel * token) {
        std::unique_lock<std::mutex> lock(mutex);
        task=std::move(fn); cancel=token; count=items; next=0; remaining=threads.size();
        ++generation; changed.notify_all();
        complete.wait(lock,[&]{return remaining==0;});
        task=nullptr; cancel=nullptr;
    }
    void close() {
        {std::lock_guard<std::mutex> lock(mutex); closing=true; changed.notify_all();}
        for(auto & thread:threads) if(thread.joinable()) thread.join();
    }
    ~Pool(){close();}
};
struct Context {
    int workers;
    uint64_t budget;
    bool simd;
    std::atomic<uint64_t> peak{0};
    std::mutex execute_mutex;
    Pool pool;
    Context(int n,uint64_t bytes,bool scalar):workers(n),budget(bytes),simd(!scalar&&avx2_ready()),pool(n){}
};
static uint64_t multiply(uint64_t a,uint64_t b) {
    if(b && a>std::numeric_limits<uint64_t>::max()/b) throw std::invalid_argument("Dimension product overflow");
    return a*b;
}
static uint64_t add(uint64_t a,uint64_t b) {
    if(a>std::numeric_limits<uint64_t>::max()-b) throw std::invalid_argument("Workspace sum overflow");
    return a+b;
}
static uint64_t workspace(int batch,int hidden,int intermediate,int threads) {
    if(batch<1 || batch>4096 || hidden<256 || intermediate<256 || hidden%256 || intermediate%256 || hidden>1048576 || intermediate>1048576 || threads<1 || threads>72)
        throw std::invalid_argument("Invalid batch, block width or worker count");
    // Returned output + mid + two Q8_K rows + bounded per-worker local state.
    auto dense=multiply(multiply(batch,add(hidden,intermediate)),sizeof(float));
    auto quant=multiply(multiply(batch,add(hidden,intermediate)/256),sizeof(block_q8_K));
    return add(add(dense,quant),multiply(threads,4096));
}
static void error_text(char * dst,uint64_t bytes,const char * message) {
    if(dst && bytes) std::snprintf(dst,size_t(bytes),"%s",message);
}
static size_t type_bytes(int type) {
    if(type==12) return sizeof(block_q4_K);
    if(type==14) return sizeof(block_q6_K);
    throw std::invalid_argument("Only Q4_K and Q6_K are supported by native CPU backend");
}
static size_t row_bytes(const Projection & p) {
    return size_t(multiply(p.cols/256,type_bytes(p.type)));
}
static void validate_projection(const Projection & p) {
    if(!p.data || p.rows<1 || p.cols<256 || p.cols%256 || p.rows>1048576 || p.cols>1048576)
        throw std::invalid_argument("Invalid packed projection dimensions or pointer");
    const uint64_t expected=multiply(p.rows,row_bytes(p));
    if(expected!=p.bytes) throw std::invalid_argument("Packed byte length does not match shape/type");
    if(uintptr_t(p.data)%alignof(block_q4_K)) throw std::invalid_argument("Packed pointer is unaligned");
    const size_t stride=type_bytes(p.type);
    for(size_t offset=0;offset<expected;offset+=stride) {
        const size_t scale=offset+(p.type==12?0:208);
        uint16_t a;std::memcpy(&a,p.data+scale,2);
        if((a&0x7c00)==0x7c00) throw std::invalid_argument("Packed weights contain non-finite scale");
        if(p.type==12){std::memcpy(&a,p.data+scale+2,2);if((a&0x7c00)==0x7c00)throw std::invalid_argument("Packed weights contain non-finite minimum");}
    }
}
static bool overlaps(const void * a,uint64_t na,const void * b,uint64_t nb) {
    const auto pa=uintptr_t(a),pb=uintptr_t(b);
    if(na>std::numeric_limits<uintptr_t>::max()-pa || nb>std::numeric_limits<uintptr_t>::max()-pb) throw std::invalid_argument("Pointer range overflow");
    return pa<pb+nb && pb<pa+na;
}
static void checked_quantize(const float * input,block_q8_K * result,int width) {
    for(int block=0;block<width;block+=256) {
        float max=0;
        for(int j=0;j<256;++j){const float x=input[block+j];if(!std::isfinite(x))throw std::invalid_argument("Non-finite CPU activation");max=std::max(max,std::fabs(x));}
        // Upstream reference computes -127/max in FP32. Prevent non-finite scale.
        if(max!=0 && max<127*std::numeric_limits<float>::min()) throw std::invalid_argument("CPU activation too small for finite Q8_K scale");
    }
    quantize_row_q8_K_ref(input,result,width);
}
static Dot dot_for(const Context & c,int type) {
    return type==12 ? (c.simd?lf_avx2_q4_K:ggml_vec_dot_q4_K_q8_K_generic)
                   : (c.simd?lf_avx2_q6_K:ggml_vec_dot_q6_K_q8_K_generic);
}

LF_API int lf_abi_version(){return 1;}
LF_API int lf_avx2_available(){return avx2_ready()?1:0;}
LF_API uint64_t lf_workspace_bytes(int b,int h,int i,int t){try{return workspace(b,h,i,t);}catch(...){return 0;}}
LF_API void * lf_create(int threads,uint64_t budget,int force_scalar,char * error,uint64_t size) {
    try {if(threads<1||threads>72||budget<4096)throw std::invalid_argument("Invalid native threads or scratch budget");return new Context(threads,budget,force_scalar!=0);}
    catch(const std::exception & e){error_text(error,size,e.what());return nullptr;}
}
LF_API void lf_destroy(void * ptr){delete static_cast<Context*>(ptr);}
LF_API void * lf_cancel_create(){try{return new Cancel();}catch(...){return nullptr;}}
LF_API void lf_cancel_set(void * ptr){if(ptr)static_cast<Cancel*>(ptr)->stop=true;}
LF_API void lf_cancel_destroy(void * ptr){delete static_cast<Cancel*>(ptr);}
LF_API uint64_t lf_peak_workspace(void * ptr){return ptr?static_cast<Context*>(ptr)->peak.load():0;}
LF_API int lf_context_simd(void * ptr){return ptr&&static_cast<Context*>(ptr)->simd?1:0;}
LF_API int lf_worker_affinity(void * ptr,int index,uint16_t * group,uint64_t * mask) {
    auto * c=static_cast<Context*>(ptr);if(!c||index<0||index>=c->workers||!group||!mask)return 0;
    *group=c->pool.affinities[index].Group;*mask=uint64_t(c->pool.affinities[index].Mask);return 1;
}
LF_API int lf_execute(void * ptr,const Projection * gate,const Projection * up,const Projection * down,
    const float * x,uint64_t input_elements,int batch,float * output,uint64_t output_elements,
    void * cancel_ptr,char * error,uint64_t error_size) {
    auto * c=static_cast<Context*>(ptr);auto * token=static_cast<Cancel*>(cancel_ptr);
    try {
        if(!c||!gate||!up||!down||!x||!output)throw std::invalid_argument("Null expert/input/output pointer");
        std::lock_guard<std::mutex> lock(c->execute_mutex);
        validate_projection(*gate);validate_projection(*up);validate_projection(*down);
        const int hidden=gate->cols,ff=gate->rows;
        if(up->rows!=ff||up->cols!=hidden||down->rows!=hidden||down->cols!=ff)throw std::invalid_argument("Gate/up/down projection shapes are incompatible");
        const uint64_t elements=multiply(batch,hidden),bytes=multiply(elements,4);
        if(input_elements!=elements||output_elements!=elements)throw std::invalid_argument("Input/output length mismatch");
        if(uintptr_t(x)%alignof(float)||uintptr_t(output)%alignof(float))throw std::invalid_argument("Unaligned float buffer");
        if(overlaps(x,bytes,output,bytes))throw std::invalid_argument("Input/output buffers overlap");
        for(const Projection * p:{gate,up,down})if(overlaps(output,bytes,p->data,p->bytes))throw std::invalid_argument("Packed weights/output overlap");
        const uint64_t required=workspace(batch,hidden,ff,c->workers);
        if(required>c->budget)throw std::invalid_argument("Native CPU workspace exceeds scratch budget");
        if(token&&token->stop.load())return 2;
        std::vector<block_q8_K> qx(size_t(batch)*hidden/256),qm(size_t(batch)*ff/256);
        std::vector<float> mid(size_t(batch)*ff);
        c->peak.store(std::max(c->peak.load(),required));
        for(int row=0;row<batch;++row)checked_quantize(x+size_t(row)*hidden,qx.data()+size_t(row)*hidden/256,hidden);
        const Dot gate_dot=dot_for(*c,gate->type),up_dot=dot_for(*c,up->type),down_dot=dot_for(*c,down->type);
        const size_t gb=row_bytes(*gate),ub=row_bytes(*up),db=row_bytes(*down);
        std::atomic<bool> invalid{false};
        c->pool.run(size_t(batch)*ff,[&](size_t index){
            const size_t row=index/ff,col=index%ff;float g=0,u=0;
            gate_dot(hidden,&g,0,gate->data+col*gb,0,qx.data()+row*hidden/256,0,1);
            up_dot(hidden,&u,0,up->data+col*ub,0,qx.data()+row*hidden/256,0,1);
            // Stable FP32 SiLU avoids exp(+large) overflow for negative gate values.
            const float activated=g>=0?g/(1+std::exp(-g)):g*std::exp(g)/(1+std::exp(g));
            const float value=activated*u;mid[index]=value;
            if(!std::isfinite(g)||!std::isfinite(u)||!std::isfinite(value))invalid=true;
        },token);
        if(token&&token->stop.load())return 2;
        if(invalid.load())throw std::invalid_argument("Non-finite CPU gate/up/intermediate result");
        for(int row=0;row<batch;++row)checked_quantize(mid.data()+size_t(row)*ff,qm.data()+size_t(row)*ff/256,ff);
        c->pool.run(size_t(batch)*hidden,[&](size_t index){
            const size_t row=index/hidden,col=index%hidden;
            down_dot(ff,output+index,0,down->data+col*db,0,qm.data()+row*ff/256,0,1);
            if(!std::isfinite(output[index]))invalid=true;
        },token);
        if(token&&token->stop.load())return 2;
        if(invalid.load())throw std::invalid_argument("Non-finite CPU output");
        return 0;
    } catch(const std::exception & e){error_text(error,error_size,e.what());return 1;}
      catch(...){error_text(error,error_size,"Unexpected native CPU failure");return 1;}
}
