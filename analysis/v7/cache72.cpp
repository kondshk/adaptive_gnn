// Canonicalization for the 6 x 6 BB instance. Each block of 9 input bits
// has a precomputed contribution to each translated or transposed syndrome.
#include <cstdint>
#include <algorithm>
using u64=uint64_t;
using u8=uint8_t;
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif
static inline u64 canonical(const u64* tab,u64 word,int& which){
    u64 best=~u64(0);
    const auto a=tab+72*(word&511), b=tab+72*(512+((word>>9)&511)),
               c=tab+72*(1024+((word>>18)&511)),d=tab+72*(1536+((word>>27)&511));
    which=0;
    for(int k=0;k<72;k++){
        u64 val=a[k]|b[k]|c[k]|d[k];
        if(val<best){best=val;which=k;}
    }
    return best;
}
API void normalize(int n,const u64* tab,const u64* raw,u64* dest){
    for(int j=0;j<n;j++){
        int which;
        dest[j]=canonical(tab,raw[j],which);
    }
}
API int gather(int n,const u64* tab,const u8* perm,const u8* syn,
               int m,const u64* keys,const float* priors,float* dest,int* misses){
    int count=0;
    for(int j=0;j<n;j++){
        u64 word=0;
        for(int i=0;i<36;i++) word|=u64(syn[72*j+i])<<i;
        int which;
        const u64 key=canonical(tab,word,which);
        auto it=std::lower_bound(keys,keys+m,key);
        if(it==keys+m || *it!=key){misses[count++]=j;continue;}
        const float* src=priors+72*(it-keys);
        for(int i=0;i<72;i++)dest[72*j+i]=src[perm[72*which+i]];
    }
    return count;
}
