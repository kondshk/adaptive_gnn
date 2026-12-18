// Materialize the round-four variable state and check inputs by lookup.
// "compress" maps the original dense key into a compact table row.
#include <algorithm>
#include <cstdint>
#include <cstring>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif
using u8=uint8_t;
API int stage(int batch, int width, const int* var, const int* adj, const u8* syn,
              const int* compress, const float* vt, const float* ct, const float* mt,
              float* variables, float* checks, float* sums) {
    for(int n=0;n<batch;n++,syn+=72){
        int w[72],c[36],id[72],slot[216];
        for(int i=0;i<72;i++)
            w[i]=syn[adj[3*i]/6]+syn[adj[3*i+1]/6]+syn[adj[3*i+2]/6];
        for(int j=0;j<36;j++){
            int a=0,b=0;
            for(int e=j*6;e<j*6+6;e++){
                int x=w[var[e]]-syn[j];
                a+=(x==0);b+=(x==1);
            }
            c[j]=28*syn[j]+a*(15-a)/2+b;
            std::memcpy(checks,ct+c[j]*width,sizeof(float)*width);
            checks+=width;
        }
        for(int i=0;i<72;i++){
            int u=c[adj[3*i]/6],v=c[adj[3*i+1]/6],z=c[adj[3*i+2]/6];
            slot[adj[3*i]]=(v<u)+(z<u);
            slot[adj[3*i+1]]=(u<v)+(z<v);
            slot[adj[3*i+2]]=(u<z)+(v<z);
            if(u>v)std::swap(u,v);
            if(v>z)std::swap(v,z);
            if(u>v)std::swap(u,v);
            id[i]=compress[z*(z+1)*(z+2)/6+v*(v+1)/2+u];
            if(id[i]<0)return 1;
            std::memcpy(variables,vt+id[i]*width,sizeof(float)*width);
            variables+=width;
        }
        for(int j=0;j<36;j++){
            std::fill_n(sums,width,0.f);
            for(int e=6*j;e<6*j+6;e++){
                const float* in=mt+(3*id[var[e]]+slot[e])*width;
                for(int k=0;k<width;k++)sums[k]+=in[k];
            }
            sums+=width;
        }
    }
    return 0;
}
