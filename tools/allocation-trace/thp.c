/* which ways of asking for memory land in huge pages: resident and huge kB of the process after touching it */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
static void show(const char*w,size_t mb){FILE*f=fopen("/proc/self/smaps_rollup","r");char t[256];long r=0,h=0;while(fgets(t,256,f)){sscanf(t,"Rss: %ld",&r);sscanf(t,"AnonHugePages: %ld",&h);}fclose(f);printf("%-34s asked %zu MB resident %ld MB in huge pages %ld MB (%.0f %%)\n",w,mb,r/1024,h/1024,100.*h/r);}
int main(int c,char**v){int k=atoi(v[1]);size_t mb=atoi(v[2]),n=mb<<20,piece=k==0?100<<10:(size_t)atol(v[3])<<10;
 char w[80];sprintf(w,"%s of %zu kB",k==0?"small pieces":k==1?"plain blocks":k==2?"blocks aligned to 2 MB":"aligned, madvise(HUGEPAGE)",piece>>10);
 for(size_t a=0;a<n;a+=piece){char*p=0;if(k<2)p=malloc(piece);else if(posix_memalign((void**)&p,2<<20,piece))return 1;if(k==3)madvise(p,piece,MADV_HUGEPAGE);for(size_t i=0;i<piece;i+=4096)p[i]=1;}
 show(w,mb);return 0;}
