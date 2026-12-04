// Host-side ABI adapter for the upstream, unmodified core partition algorithm.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <type_traits>
#include <vector>
#define KERNEL_STATUS_OK 0
#define KERNEL_STATUS_PARAM_INVALID 1
#define REGISTER_CPU_KERNEL(...)
#define KERNEL_LOG_ERROR(...) do { std::fprintf(stderr, __VA_ARGS__); std::fputc('\n',stderr); } while(0)
namespace aicpu {
struct Tensor {int32_t* ptr; std::vector<int64_t> dims; void* GetData(){return ptr;} Tensor* GetTensorShape(){return this;} int64_t GetDimSize(size_t i){return dims.at(i);} };
struct CpuKernelContext {
    Tensor* inputs[9]{}; Tensor* output{}; std::map<std::string,int64_t> attrs;
    std::map<std::string,std::string> strings;
    Tensor* Input(int i){return inputs[i];} Tensor* Output(int){return output;}
};
struct CpuKernel { virtual uint32_t Compute(CpuKernelContext&) = 0; };
template<class T> bool GetAttrValue(CpuKernelContext& c,const char* k,T& v) {
    if constexpr(std::is_same_v<T,std::string>) { if(!c.strings.count(k))return false; v=c.strings.at(k); }
    else { if(!c.attrs.count(k))return false; v=static_cast<T>(c.attrs.at(k)); } return true;
}
template<class T> void GetAttrValueOpt(CpuKernelContext& c,const char* k,T& v){GetAttrValue(c,k,v);}
}
