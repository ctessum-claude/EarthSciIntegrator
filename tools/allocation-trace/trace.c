/* measuring only: every allocation of a window of columns by call stack, with how long it lives */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <execinfo.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <malloc.h>
#include <unistd.h>
#define F 48
#define NS (1<<21)
#define NL (1<<25)
typedef struct{uint64_t h;int d;void*pc[F];long n[2][6],b[2][6];size_t lo,hi;}Site;
typedef struct{void*p;uint32_t site;uint32_t size;uint32_t e[5];uint8_t ph,st;}Live;
static Site*S;static Live*L;static long E[5];static int phase,ready,on;static long used,pieces;static long A0=0,A1=0,col,cols,all[2][2];
static __thread int in;static int lk;static size_t most=~0UL;
static void*(*rm)(size_t);static void*(*rr)(void*,size_t);static void*(*rc)(size_t,size_t);static int(*rp)(void**,size_t,size_t);static void*(*ra)(size_t,size_t);static void(*rf)(void*);
static char boot[1<<16];static size_t bo;
static void init(void){static int busy;if(rm||busy)return;busy=1;rc=dlsym(RTLD_NEXT,"calloc");rr=dlsym(RTLD_NEXT,"realloc");rp=dlsym(RTLD_NEXT,"posix_memalign");ra=dlsym(RTLD_NEXT,"aligned_alloc");rf=dlsym(RTLD_NEXT,"free");rm=dlsym(RTLD_NEXT,"malloc");busy=0;}
static void lock(void){while(__atomic_exchange_n(&lk,1,__ATOMIC_ACQUIRE));}static void unlock(void){__atomic_store_n(&lk,0,__ATOMIC_RELEASE);}
__attribute__((constructor)) static void c(void){init();if(!getenv("TRACE_OUT"))return;in=1;void*b[2];backtrace(b,2);S=rc(NS,sizeof*S);L=rc(NL,sizeof*L);in=0;A0=atol(getenv("TRACE_FROM"));A1=atol(getenv("TRACE_TO"));if(getenv("TRACE_MOST"))most=atol(getenv("TRACE_MOST"));ready=1;}
/* scopes: 0 a call, 1 a pass, 2 a node, 3 a column's step, 4 a request; a longer one ends every shorter one */
void l12_tick(int k){for(int i=0;i<=k&&i<5;i++)E[i]++;if(k==3){col++;on=ready&&col>A0&&col<=A1;if(on)cols++;}}
void l12_phase(int p){phase=p;}
/* a window from a request's arrival to its first column, with TRACE_START */
void l12_start(void){static int n;for(int i=0;i<5;i++)E[i]++;if(ready&&!n++&&getenv("TRACE_START"))on=1;}
static uint64_t hp(void*p){uint64_t x=(uint64_t)p>>4;return(x*0x9E3779B97F4A7C15ull)>>39;}
static void note(void*p,size_t s){if(!on||in||!p||s>most)return;in=1;void*b[F+2];int k=backtrace(b,F+2)-2;if(k<0)k=0;uint64_t h=1469598103934665603ull;for(int i=0;i<k;i++)h=(h^(uint64_t)b[i+2])*1099511628211ull;h|=1;lock();
 uint32_t i=h>>40&(NS-1);while(S[i].h&&S[i].h!=h)i=(i+1)&(NS-1);if(!S[i].h){if(++used>NS/2){write(2,"trace: too many call stacks\n",28);_exit(3);}S[i].h=h;S[i].d=k;memcpy(S[i].pc,b+2,k*sizeof(void*));S[i].lo=s;}
 if(s<S[i].lo)S[i].lo=s;if(s>S[i].hi)S[i].hi=s;all[phase][0]++;all[phase][1]+=s;
 if(++pieces>NL/2){write(2,"trace: too many pieces\n",23);_exit(3);}uint32_t j=hp(p)&(NL-1);while(L[j].st==1)j=(j+1)&(NL-1);L[j].p=p;L[j].site=i;L[j].size=s;for(int q=0;q<5;q++)L[j].e[q]=E[q];L[j].ph=phase;L[j].st=1;unlock();in=0;}
static void drop(void*p){if(!ready||in||!p)return;in=1;lock();uint32_t j=hp(p)&(NL-1);while(L[j].st&&!(L[j].st==1&&L[j].p==p))j=(j+1)&(NL-1);
 if(L[j].st==1){int c=0;while(c<5&&L[j].e[c]!=(uint32_t)E[c])c++;Site*s=S+L[j].site;s->n[L[j].ph][c]++;s->b[L[j].ph][c]+=L[j].size;L[j].st=2;}unlock();in=0;}
void*malloc(size_t s){if(!rm)init();if(!rm){void*p=boot+bo;bo+=(s+31)&~15UL;return p;}void*p=rm(s);note(p,s);return p;}
void*calloc(size_t a,size_t b){if(!rc){void*p=boot+bo;bo+=(a*b+31)&~15UL;return p;}void*p=rc(a,b);note(p,a*b);return p;}
void*realloc(void*p,size_t s){if(!rr)init();if((char*)p>=boot&&(char*)p<boot+sizeof boot){void*q=malloc(s);size_t m=boot+sizeof boot-(char*)p;memcpy(q,p,s<m?s:m);return q;}drop(p);void*q=rr(p,s);note(q,s);return q;}
int posix_memalign(void**p,size_t a,size_t s){if(!rp)init();int r=rp(p,a,s);if(!r)note(*p,s);return r;}
void*aligned_alloc(size_t a,size_t s){if(!ra)init();void*p=ra(a,s);note(p,s);return p;}
void free(void*p){if((char*)p>=boot&&(char*)p<boot+sizeof boot)return;if(!rf)init();drop(p);rf(p);}
__attribute__((destructor)) static void end(void){if(!ready)return;in=1;for(long j=0;j<NL;j++)if(L[j].st==1){Site*s=S+L[j].site;s->n[L[j].ph][5]++;s->b[L[j].ph][5]+=L[j].size;}
 FILE*o=fopen(getenv("TRACE_OUT"),"w");FILE*m=fopen("/proc/self/maps","r");char t[600];while(fgets(t,600,m))fputs(t,o);fclose(m);fprintf(o,"====\ncolumns %ld calls %ld %ld bytes %ld %ld\n",cols,all[0][0],all[1][0],all[0][1],all[1][1]);
 for(int i=0;i<NS;i++)if(S[i].h&&(!getenv("TRACE_LASTING")||S[i].n[0][5]||S[i].n[1][5])){fprintf(o,"%zu %zu",S[i].lo,S[i].hi);for(int p=0;p<2;p++)for(int c=0;c<6;c++)fprintf(o," %ld %ld",S[i].n[p][c],S[i].b[p][c]);for(int k=0;k<S[i].d;k++)fprintf(o," %lx",(long)S[i].pc[k]);fputc('\n',o);}fclose(o);}
