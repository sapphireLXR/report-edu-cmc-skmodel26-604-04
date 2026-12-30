#include <algorithm>
#include <cmath>
#include <cstdio>
using namespace std;
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>
#include <mpi.h>
#include <omp.h>
#include <cstdlib>
#include <cerrno>
#include <sys/stat.h>
#include <climits>
#include <cstdint>
#include <cstring>
#include <chrono>
#ifndef SERIAL_ONLY
#endif

int M, N;
int P1=1,P2=1;

double X1=0.0,X2=4.0;
double Y1=-2.0,Y2=2.0;
double h1=0.0,h2=0.0,eps=0.0;

const double delta=2e-5;
// 积分条带数固定为200，见 cell_gpu()。
int myrank=0,nprocs=1;

#ifndef SERIAL_ONLY
MPI_Comm cart_comm=MPI_COMM_NULL;
#endif

inline double wall_now()
{
    using clock=chrono::steady_clock;
    return chrono::duration<double>(clock::now().time_since_epoch()).count();
}

inline double now()
{
#ifdef SERIAL_ONLY
    using clock=chrono::steady_clock;
    return chrono::duration<double>(clock::now().time_since_epoch()).count();
#else
    return MPI_Wtime();
#endif
}

inline void abort_all(int code=1)
{
#ifndef SERIAL_ONLY
    MPI_Abort(MPI_COMM_WORLD,code);
#endif
    exit(code);
}

inline void barrier()
{
#ifndef SERIAL_ONLY
    MPI_Barrier(cart_comm);
#endif
}

inline size_t index(int i,int j,int stride){return static_cast<size_t>(i)*stride+j;}
inline double v0(double x,double y){return sin(x+y);}
bool positive(const char* s,int& x)
{
    char* end=nullptr; errno=0;
    long v=strtol(s,&end,10);
    if(errno || end==s || *end || v<1 || v>=INT_MAX-2) return false;
    x=static_cast<int>(v); return true;
}

bool Choose()
{
    double best=1e100;
    bool found=false;
    for(int d=1;d<=nprocs/d;++d) if(nprocs%d==0)
    {
        const int q=nprocs/d, cand[2][2]={{d,q},{q,d}};
        for(int c=0;c<2;++c)
        {
            int a=cand[c][0],b=cand[c][1],m=M-1,n=N-1;
            if(a>m || b>n) continue;
            double minbl=1e100,maxbl=0;
            for(int px=0;px<a;++px)
                for(int py=0;py<b;++py)
                {
                    int rr=m/a+(px<m%a),cc=n/b+(py<n%b);
                    double ratio=double(rr+1+(px==a-1))/(cc+1+(py==b-1));
                    minbl=min(minbl,ratio); maxbl=max(maxbl,ratio);
                }
            if(minbl<0.5 || maxbl>2.0) continue;
            double score=fabs(log((double(m)/a)/(double(n)/b)));
            if(score<best){best=score;P1=a;P2=b;found=true;}
        }
    }
    return found;
}

struct shuju
{
    int firstR,firstC,rows,cols,stride,coords[2],neighbors[4];
    size_t size,interior,edge_size;
    int counts[4],offsets[4];
};

shuju Region()
{
    shuju p={};
#ifdef SERIAL_ONLY
    p.coords[0]=p.coords[1]=0;
    for(int d=0;d<4;++d) p.neighbors[d]=-1;
#else
    MPI_Cart_coords(cart_comm,myrank,2,p.coords);
    MPI_Cart_shift(cart_comm,0,1,&p.neighbors[0],&p.neighbors[1]);
    MPI_Cart_shift(cart_comm,1,1,&p.neighbors[2],&p.neighbors[3]);
#endif
    int px=p.coords[0],py=p.coords[1],m=M-1,n=N-1;
    p.rows=m/P1+(px<m%P1); p.cols=n/P2+(py<n%P2);
    p.firstR=px*(m/P1)+min(px,m%P1);
    p.firstC=py*(n/P2)+min(py,n%P2);
    p.stride=p.cols+2;
    if(size_t(p.rows+2)>numeric_limits<size_t>::max()/size_t(p.stride)/72){cerr<<"Grid allocation overflows size_t\n";abort_all();}
    p.size=size_t(p.rows+2)*p.stride;
    p.interior=size_t(p.rows)*p.cols;
    //Alltoallv位移单位为double。两个方向的行和列分别连续存储
    if(2LL*(static_cast<long long>(p.rows)+p.cols)>INT_MAX){cerr<<"Halo too large for MPI int counts\n";abort_all();}
    p.offsets[0]=0;p.offsets[1]=p.cols;p.offsets[2]=2*p.cols;p.offsets[3]=2*p.cols+p.rows;
    p.counts[0]=p.counts[1]=p.cols;p.counts[2]=p.counts[3]=p.rows;
    p.edge_size=2ULL*(static_cast<size_t>(p.rows)+p.cols);
#ifdef SERIAL_ONLY
    for(int d=0;d<4;++d) p.counts[d]=0;
#else
    for(int d=0;d<4;++d) if(p.neighbors[d]==MPI_PROC_NULL) p.counts[d]=0;
#endif
    return p;
}

struct saveresult{long long iter,restarts;double dd;bool converged;};
//每项分别写入最大 myrank 计时与平均值，重叠计时项不能直接相加。
enum Phase
{
    INIT_GEOM, INIT_RUNTIME, INIT_ALLOC, INIT_ZERO, PRECOND, DIRECTION,
    PACK, MAT_INTERIOR, MAT_EDGE, UNPACK, DOT, UPDATE, RESTORE, RESIDUAL,
    REDUCE_WARP, H2D, D2H, MPI_NEIGHBOR, MPI_WAIT, COMM_WINDOW, COMM_OVERLAP,
    MPI_REDUCE, SOLVE, OUTPUT, CLEANUP, TOTAL, PHASES
};
const char* phase_name[PHASES]={
    "coefficient_initialization","runtime_initialization","allocation","zero_initialization",
    "precondition_and_rho","direction_update","halo_pack","matvec_interior","matvec_boundary",
    "halo_unpack","dot_product","solution_residual_update_dd_J","restore_solution","true_residual",
    "warp_partial_reduction","copy_H2D","copy_D2H","MPI_neighbor_call_and_wait","MPI_wait",
    "communication_window","communication_overlap_observed","MPI_allreduce","solve","output",
    "cleanup","total"
};
struct Timing{double t[PHASES];Timing(){fill(t,t+PHASES,0.0);}};
struct Scope{Timing& tm;Phase ph;double start;Scope(Timing& t,Phase p):tm(t),ph(p),start(now()){}~Scope(){tm.t[ph]+=now()-start;}};
inline void sum_all(const double* a,double* b,int count,Timing& tm)
{
#ifdef SERIAL_ONLY
    for(int k=0;k<count;++k)b[k]=a[k];
#else
    Scope w(tm,MPI_REDUCE);
    MPI_Allreduce(a,b,count,MPI_DOUBLE,MPI_SUM,cart_comm);
#endif
}
bool folder(const string& dir)
{
    int ok=1;
    if(myrank==0 && mkdir(dir.c_str(),0775)!=0)
    {
        struct stat st;
        if(errno!=EEXIST || stat(dir.c_str(),&st)!=0 || !S_ISDIR(st.st_mode)) ok=0;
    }
#ifndef SERIAL_ONLY
    MPI_Bcast(&ok,1,MPI_INT,0,cart_comm);
#endif
    return ok!=0;
}
bool all_success(bool local)
{
    int a=local?1:0,b=a;
#ifndef SERIAL_ONLY
    MPI_Allreduce(&a,&b,1,MPI_INT,MPI_MIN,cart_comm);
#endif
    return b!=0;
}
bool savelocal(const string& dir,const shuju& p,const double* x)
{
    const string name=dir+"/solution_px"+to_string(p.coords[0])+"_py"+to_string(p.coords[1])+".txt";
    FILE* f=fopen(name.c_str(),"w");
    if(!f) return false;
    int ilo=p.firstR+(p.coords[0]==0?0:1);
    int ihi=p.firstR+p.rows+(p.coords[0]==P1-1?1:0);
    int jlo=p.firstC+(p.coords[1]==0?0:1);
    int jhi=p.firstC+p.cols+(p.coords[1]==P2-1?1:0);
    fprintf(f,"# global_i global_j x y solution\n");
    for(int gi=ilo;gi<=ihi;++gi) for(int gj=jlo;gj<=jhi;++gj){
        double xx=X1+gi*h1,yy=Y1+gj*h2;
        double w=(gi==0||gi==M||gj==0||gj==N)?v0(xx,yy):x[index(gi-p.firstR,gj-p.firstC,p.stride)];
        fprintf(f,"%d %d %.17g %.17g %.17g\n",gi,gj,xx,yy,w);
    }
    bool ok=!ferror(f);return fclose(f)==0 && ok;
}
// timing.csv 的 max 与 mean 各自独立；不把不同 myrank 的最大计时相加。
bool saveglo(const string& dir,const char* model,int threads,const saveresult& res,const Timing& tm,bool metrics_only,long long limit,double allocated_fraction=0.,double min_gpu_fraction=0.,bool overlap_enabled=true)
{
    double mx[PHASES],avg[PHASES];
#ifndef SERIAL_ONLY
    MPI_Reduce(tm.t,mx,PHASES,MPI_DOUBLE,MPI_MAX,0,cart_comm);
    MPI_Reduce(tm.t,avg,PHASES,MPI_DOUBLE,MPI_SUM,0,cart_comm);
#else
    copy(tm.t,tm.t+PHASES,mx);copy(tm.t,tm.t+PHASES,avg);
#endif
    bool ok=true;
    if(myrank==0)
    {
        FILE* f=fopen((dir+"/global_info.txt").c_str(),"w");
        if(!f) ok=false;
        else{
            fprintf(f,"model %s\nM %d\nN %d\nX1 %.17g\nX2 %.17g\nY1 %.17g\nY2 %.17g\n",model,M,N,X1,X2,Y1,Y2);
            fprintf(f,"h1 %.17g\nh2 %.17g\neps %.17g\nP1 %d\nP2 %d\nMPI_processes %d\nthreads_per_process %d\n",h1,h2,eps,P1,P2,nprocs,threads);
            fprintf(f,"delta %.17g\niterations %lld\nrestarts %lld\ndd %.17g\nconverged %d\niteration_limit %lld\nmetrics_only %d\n",delta,res.iter,res.restarts,res.dd,res.converged?1:0,limit,metrics_only?1:0);
            fprintf(f,"overlap_enabled %d\n",overlap_enabled?1:0);
            fprintf(f,"solve_time_seconds %.17g\ntotal_time_seconds %.17g\nmax_device_allocated_fraction %.17g\nmin_device_allocated_fraction %.17g\n",mx[SOLVE],mx[TOTAL],allocated_fraction,min_gpu_fraction);
            bool clean=!ferror(f);if(fclose(f)!=0||!clean)ok=false;
        }
        f=fopen((dir+"/timing.csv").c_str(),"w");
        if(!f)ok=false;
        else
        {
            fprintf(f,"phase,max_seconds,mean_seconds\n");
            for(int i=0;i<PHASES;++i)fprintf(f,"%s,%.12g,%.12g\n",phase_name[i],mx[i],avg[i]/nprocs);
            bool clean=!ferror(f);if(fclose(f)!=0||!clean)ok=false;
        }
        cout<<setprecision(10)<<"Iterations: "<<res.iter<<"\nrestarts: "<<res.restarts
            <<"\nFinal dd: "<<res.dd<<"\nConverged: "<<res.converged
            <<"\nSolve time: "<<mx[SOLVE]<<" s\nTotal time: "<<mx[TOTAL]<<" s\nOutput directory: "<<dir<<"\n";
    }
    return all_success(ok);
}

struct Options{bool metrics=false,no_overlap=false;long long limit=0;string dir;int threads=1;};
bool options(int argc,char** argv,Options& o,bool hybrid=false)
{
    if(argc<3||!positive(argv[1],M)||!positive(argv[2],N)||M<2||N<2) return false;
    int pos=3;
    if(hybrid&&(argc<=pos||!positive(argv[pos++],o.threads)))return false;
    while(pos<argc)
    {
        string s=argv[pos++];
        if(s=="--metrics-only")o.metrics=true;
        else if(s=="--no-overlap")o.no_overlap=true;
        else if(s=="--max-iter")
        {
            int n;if(pos>=argc||!positive(argv[pos++],n))return false;o.limit=n;
        }
        else if(s=="--output")
        {
            if(pos>=argc||!o.dir.empty())return false;o.dir=argv[pos++];
        }
        else return false;
    }
    return true;
}
void geometry(){h1=(X2-X1)/M;h2=(Y2-Y1)/N;double h=max(h1,h2);eps=h*h;}
//MPI_Init/MPI_Finalize 不能使用 MPI_Wtime 在 MPI 生命周期之外计时
//这里用steady_clock 每rank独立保存完整生命周期（不含本文件写入
bool lifecycle(const string& dir,double init_sec,double final_sec,double end_to_end)
{
    FILE* f=fopen((dir+"/lifecycle_rank"+to_string(myrank)+".txt").c_str(),"w");
    if(!f)return false;
    fprintf(f,"mpi_init_seconds %.12g\nmpi_finalize_and_comm_free_seconds %.12g\nend_to_end_seconds %.12g\n",init_sec,final_sec,end_to_end);
    bool ok=!ferror(f);return fclose(f)==0&&ok;
}
long long iteration_limit(const Options& o)
{
    long long n=static_cast<long long>(M-1)*(N-1);
    return o.limit?min(n,o.limit):n;
}

//CUDA 核函数和求解器
#include <cuda_runtime.h>

#define CUDA(call) do { cudaError_t cuda_status_=(call); if(cuda_status_!=cudaSuccess){ cerr<<"Rank "<<myrank<<" CUDA "<<#call<<": "<<cudaGetErrorString(cuda_status_)<<"\n";abort_all();} }while(0)
#define KERNEL_CHECK() CUDA(cudaGetLastError())
const int BLOCK=256;
struct Pair {double a,b;};
struct Grid
{
    int rows,cols,s,firstR,firstC,M,N;
    size_t n,edge;
    double h1,h2,eps,area,ix,iy;
};
Grid device_grid(const shuju& p)
{
    return {p.rows,p.cols,p.stride,p.firstR,p.firstC,M,N,p.interior,p.edge_size, h1,h2,eps,h1*h2,1/(h1*h1),1/(h2*h2)};
}
__device__ size_t id(size_t t,const Grid& g)
{
    if(g.n<=0x7fffffffULL)
    {
        unsigned int q=static_cast<unsigned int>(t)/static_cast<unsigned int>(g.cols);
        return (size_t(q)+1)*g.s+static_cast<unsigned int>(t)-q*static_cast<unsigned int>(g.cols)+1;
    }
    return (t/g.cols+1)*g.s+t%g.cols+1;
}
__device__ size_t jump(){return size_t(blockDim.x)*gridDim.x;}
__device__ size_t tid(){return size_t(blockIdx.x)*blockDim.x+threadIdx.x;}

//保持MPI版的200条中点积分与罚参数；只跳过肯定不相交的单元
//全覆盖单元的条带高度恒定，仍做200次累加，保留原来的积分离散
__device__ double cell_gpu(double xc,double yc,const Grid& g)
{
    double xa=fmax(xc-.5*g.h1,0.),xb=fmin(xc+.5*g.h1,4.);
    double ya=fmax(yc-.5*g.h2,-2.),yb=fmin(yc+.5*g.h2,2.);
    if(xa>=xb||ya>=yb||xb<=1.||xa>=3.)return 0.;
    double near_y=(ya<=0.&&yb>=0.)?0.:fmin(fabs(ya),fabs(yb));
    double xmax=fmin(xb,3.);
    if(near_y>=.5*sqrt(fmax(0.,xmax*xmax-1.)))return 0.;
    double dx=(xb-xa)/200.,area=0.;
    if(xa>=1.&&xb<=3.&&fmax(fabs(ya),fabs(yb))<=.5*sqrt(fmax(0.,xa*xa-1.)))
    {
        const double strip=(yb-ya)*dx;
        for(int q=0;q<200;++q)area+=strip;
        return area;
    }
    for(int q=0;q<200;++q)
    {
        double x=xa+(q+.5)*dx;
        if(x<=1.||x>=3.)continue;
        double y=.5*sqrt(fmax(0.,x*x-1.));
        area+=fmax(0.,fmin(yb,y)-fmax(ya,-y))*dx;
    }
    return area;
}
__global__ void diedai_gpu(Grid g,double* Q,double* B,double* D,double* r)
{
    for(size_t t=tid();t<g.n;t+=jump())
    {
        int gi=g.firstR+int(t/g.cols)+1,gj=g.firstC+int(t%g.cols)+1;
        double xc=gi*g.h1,yc=-2.+gj*g.h2;
        double F=fmin(1.,fmax(0.,cell_gpu(xc,yc,g)/g.area));
        size_t k=id(t,g);
        Q[k]=(1.-F)/(g.eps*g.eps);
        D[k]=2./(g.h1*g.h1)+2./(g.h2*g.h2)+Q[k];
        double rhs=F+Q[k]*sin(xc+yc);
        const int di[4]={-1,1,0,0},dj[4]={0,0,-1,1};
        for(int d=0;d<4;++d){
            int ni=gi+di[d],nj=gj+dj[d];
            if(ni==0||ni==g.M||nj==0||nj==g.N)
            {
                double h=d<2?g.h1:g.h2;
                rhs+=sin(ni*g.h1+(-2.+nj*g.h2))/(h*h);
            }
        }
        B[k]=r[k]=rhs;
    }
}

//归约只用寄存器、warp shuffle和全局内存 所有warp全员参与；
//不足的元素贡献0。没有shared，不使用CC>=6.0的double atomicAdd。
__device__ double down(double v,int d)
{
#if CUDART_VERSION >= 9000
    return __shfl_down_sync(0xffffffffu,v,d);
#else
    return __shfl_down(v,d);
#endif
}
__device__ Pair warp_sum(Pair p)
{
    for(int d=16;d>0;d/=2){p.a+=down(p.a,d);p.b+=down(p.b,d);}
    return p;
}
__device__ void write_partial(Pair p,Pair* sums)
{
    p=warp_sum(p);
    if((threadIdx.x&31)==0)sums[tid()/32]=p;
}
__global__ void finish_sum(const Pair* parts,int count,Pair* result)
{
    Pair p={0.,0.};
    for(int k=threadIdx.x;k<count;k+=32){p.a+=parts[k].a;p.b+=parts[k].b;}
    p=warp_sum(p);
    if(threadIdx.x==0)*result=p;
}

__global__ void precond(Grid g,const double* D,const double* r,double* z,Pair* sums)
{
    Pair p={0.,0.};
    for(size_t t=tid();t<g.n;t+=jump()){
        size_t k=id(t,g);double v=r[k]/D[k];z[k]=v;
        p.a+=r[k]*v*g.area;
    }
    write_partial(p,sums);
}
__global__ void direction(Grid g,const double* z,double* p,double beta,bool fresh)
{
    for(size_t t=tid();t<g.n;t+=jump()){
        size_t k=id(t,g);p[k]=fresh?z[k]:z[k]+beta*p[k];
    }
}
__global__ void neiji_gpu(Grid g,const double* a,const double* b,Pair* sums)
{
    Pair p={0.,0.};
    for(size_t t=tid();t<g.n;t+=jump()){size_t k=id(t,g);p.a+=a[k]*b[k]*g.area;}
    write_partial(p,sums);
}
__global__ void update(Grid g,const double* B,double* x,double* old,double* r, const double* p,const double* Ap,double alpha,Pair* sums)
{
    Pair v={0.,0.};
    for(size_t t=tid();t<g.n;t+=jump())
    {
        size_t k=id(t,g);double prev=x[k];
        old[k]=prev;x[k]=prev+alpha*p[k];r[k]-=alpha*Ap[k];
        double d=x[k]-prev;
        v.a+=d*d*g.area;
        v.b+=(B[k]+r[k])*x[k]*g.area;
    }
    write_partial(v,sums);
}
__global__ void restore(Grid g,double* x,const double* old)
{
    for(size_t t=tid();t<g.n;t+=jump()){size_t k=id(t,g);x[k]=old[k];}
}
__global__ void residual(Grid g,const double* B,const double* Ax,const double* x,double* r,Pair* sums)
{
    Pair p={0.,0.};
    for(size_t t=tid();t<g.n;t+=jump())
    {
        size_t k=id(t,g);r[k]=B[k]-Ax[k];p.a+=(B[k]+r[k])*x[k]*g.area;
    }
    write_partial(p,sums);
}

//GPU打包边缘；MPI只收发pinned host buffer兼容非CUDA-aware MPI
__global__ void pack(Grid g,const double* x,double* send)
{
    for(size_t t=tid();t<g.edge;t+=jump())
    {
        size_t k;
        if(t<size_t(g.cols))k=g.s+t+1;
        else if(t<2ULL*g.cols)k=size_t(g.rows)*g.s+t-g.cols+1;
        else if(t<2ULL*g.cols+g.rows)k=(t-2ULL*g.cols+1)*g.s+1;
        else k=(t-2ULL*g.cols-g.rows+1)*g.s+g.cols;
        send[t]=x[k];
    }
}
__global__ void unpack(Grid g,double* x,const double* recv)
{
    for(size_t t=tid();t<g.edge;t+=jump())
    {
        size_t k;
        if(t<size_t(g.cols))k=t+1;
        else if(t<2ULL*g.cols)k=size_t(g.rows+1)*g.s+t-g.cols+1;
        else if(t<2ULL*g.cols+g.rows)k=(t-2ULL*g.cols+1)*g.s;
        else k=(t-2ULL*g.cols-g.rows+1)*g.s+g.cols+1;
        x[k]=recv[t]; // MPI_PROC_NULL 对应 host recv 初始化为 0 且永不被修改
    }
}
__device__ void stencil(Grid g,const double* Q,const double* x,double* Ax,size_t k)
{
    double cen=x[k];
    Ax[k]=(2.*cen-x[k-g.s]-x[k+g.s])*g.ix+(2.*cen-x[k-1]-x[k+1])*g.iy+Q[k]*cen;
}
__global__ void interior(Grid g,const double* Q,const double* x,double* Ax)
{
    int ni=g.rows-2,nj=g.cols-2;
    if(ni<=0||nj<=0)return;
    for(size_t t=tid();t<size_t(ni)*nj;t+=jump())stencil(g,Q,x,Ax,(t/nj+2)*g.s+t%nj+2);
}
//精确枚举四条边，避免全网格扫描、重复角点；rows/cols=1也正确
__global__ void boundary(Grid g,const double* Q,const double* x,double* Ax)
{
    size_t nrows=g.rows>1?2ULL*g.cols:g.cols;
    size_t side=g.rows>2?g.rows-2:0;
    size_t n=nrows+side*(g.cols>1?2:1);
    for(size_t t=tid();t<n;t+=jump())
    {
        size_t k;
        if(t<size_t(g.cols))k=g.s+t+1;
        else if(t<nrows)k=size_t(g.rows)*g.s+t-g.cols+1;
        else if(t<nrows+side)k=(t-nrows+2)*g.s+1;
        else k=(t-nrows-side+2)*g.s+g.cols;
        stencil(g,Q,x,Ax,k);
    }
}

// CUDA event计时：记录每个 kernel、copy，在本来就需要的标量同步后收集，避免为每个kernel强制同步。事件对象循环复用，不随迭代次数增长。
struct GpuTimer
{
    struct E {cudaEvent_t begin,end;Phase phase;};
    struct Overlap {int pack,inner,unpack;cudaEvent_t origin;};
    Timing& tm;vector<E> es;vector<Overlap> overlaps;int used;
    GpuTimer(Timing& t):tm(t),used(0){}
    int begin(Phase p,cudaStream_t s)
    {
        int i=used++;
        if(i==int(es.size()))
        {
            E e={};CUDA(cudaEventCreate(&e.begin));CUDA(cudaEventCreate(&e.end));es.push_back(e);
        }
        es[i].phase=p;CUDA(cudaEventRecord(es[i].begin,s));return i;
    }
    void end(int i,cudaStream_t s){CUDA(cudaEventRecord(es[i].end,s));}
    double elapsed(cudaEvent_t a,cudaEvent_t b)
    {
        float ms=0;CUDA(cudaEventElapsedTime(&ms,a,b));return double(ms)*1e-3;
    }
    void collect()
    {
        for(int i=0;i<used;++i)tm.t[es[i].phase]+=elapsed(es[i].begin,es[i].end);
        for(const auto& o:overlaps){
            double window=elapsed(es[o.pack].begin,es[o.unpack].end);
            tm.t[COMM_WINDOW]+=window;
            if(o.inner>=0)
            {
                double a=elapsed(o.origin,es[o.inner].begin);
                double b=elapsed(o.origin,es[o.inner].end);
                double c=elapsed(o.origin,es[o.pack].begin);
                double d=elapsed(o.origin,es[o.unpack].end);
                tm.t[COMM_OVERLAP]+=max(0.,min(d,b)-max(c,a));
            }
        }
        used=0;overlaps.clear();
    }
    void release(){for(auto& e:es){CUDA(cudaEventDestroy(e.begin));CUDA(cudaEventDestroy(e.end));}es.clear();}
};

struct Device
{
    Grid g;const shuju& host;Timing& tm;GpuTimer timer;
    cudaStream_t compute,comm;cudaEvent_t ready,halo_ready;
    double *Q,*B,*D,*x,*r,*z,*p,*Ap,*old,*send_d,*recv_d,*send_h,*recv_h;
    Pair *partials,*result,*scalar_h;
    int blocks,parts,edge_blocks;
    bool exchange,overlap_enabled;
    size_t bytes=0;
    double gpu_fraction=0.,free_before=0.;
    template<class T> void alloc(T*& a,size_t n)
    {
        CUDA(cudaMalloc(reinterpret_cast<void**>(&a),n*sizeof(T)));bytes+=n*sizeof(T);
    }
    Device(const shuju& h,Timing& t,int sms,bool overlap):g(device_grid(h)),host(h),tm(t),timer(t),overlap_enabled(overlap){
        Scope w(tm,INIT_ALLOC);
        blocks=int(min((g.n+BLOCK-1)/BLOCK,size_t(max(1,sms)*8)));
        parts=blocks*(BLOCK/32);
        edge_blocks=int(min((g.edge+BLOCK-1)/BLOCK,size_t(max(1,sms)*8)));
        exchange=nprocs>1;
        size_t free_b,total_b;CUDA(cudaMemGetInfo(&free_b,&total_b));free_before=double(free_b);
        CUDA(cudaStreamCreateWithFlags(&compute,cudaStreamNonBlocking));
        CUDA(cudaStreamCreateWithFlags(&comm,cudaStreamNonBlocking));
        CUDA(cudaEventCreate(&ready));
        CUDA(cudaEventCreateWithFlags(&halo_ready,cudaEventDisableTiming));
        size_t need=9*h.size*sizeof(double)+2*g.edge*sizeof(double)+(parts+1)*sizeof(Pair);
        if(need>free_b){cerr<<"Rank "<<myrank<<": need "<<need<<" bytes, free "<<free_b<<"\n";abort_all();}
        alloc(Q,h.size);alloc(B,h.size);alloc(D,h.size);
        alloc(x,h.size);alloc(r,h.size);alloc(z,h.size);alloc(p,h.size);alloc(Ap,h.size);alloc(old,h.size);
        alloc(send_d,g.edge);alloc(recv_d,g.edge);alloc(partials,parts);alloc(result,1);
        CUDA(cudaMallocHost(reinterpret_cast<void**>(&send_h),g.edge*sizeof(double)));
        CUDA(cudaMallocHost(reinterpret_cast<void**>(&recv_h),g.edge*sizeof(double)));
        CUDA(cudaMallocHost(reinterpret_cast<void**>(&scalar_h),sizeof(Pair)));
        fill(recv_h,recv_h+g.edge,0.);
        gpu_fraction=double(bytes)/total_b;
        size_t free_after,total_after;CUDA(cudaMemGetInfo(&free_after,&total_after));
        cout<<"Rank "<<myrank<<" GPU allocated bytes: "<<bytes<<", total: "<<total_b
            <<", free before: "<<free_b<<", free after: "<<free_after<<", allocated fraction: "<<gpu_fraction<<"\n";
    }
    void init()
    {
        int e=timer.begin(INIT_ZERO,compute);
        //只有x、p的外边框必须为零；其余内部元素均由 kernel 写入
        CUDA(cudaMemsetAsync(x,0,host.size*sizeof(double),compute));
        CUDA(cudaMemsetAsync(p,0,host.size*sizeof(double),compute));
        timer.end(e,compute);
        e=timer.begin(INIT_GEOM,compute);
        diedai_gpu<<<blocks,BLOCK,0,compute>>>(g,Q,B,D,r);KERNEL_CHECK();
        timer.end(e,compute);CUDA(cudaStreamSynchronize(compute));timer.collect();
    }
    Pair reduce(Phase /*source*/)
    {
        int e=timer.begin(REDUCE_WARP,compute);
        finish_sum<<<1,32,0,compute>>>(partials,parts,result);KERNEL_CHECK();timer.end(e,compute);
        e=timer.begin(D2H,compute);
        CUDA(cudaMemcpyAsync(scalar_h,result,sizeof(Pair),cudaMemcpyDeviceToHost,compute));timer.end(e,compute);
        CUDA(cudaStreamSynchronize(compute));timer.collect();
        return *scalar_h;
    }
    void gonge(double* v)
    {
        int pi=-1,ii=-1,ui=-1;
        if(exchange)
        {
            //v由compute stream上的前一kernel产生 通信stream等待该事件
            CUDA(cudaEventRecord(ready,compute));CUDA(cudaStreamWaitEvent(comm,ready,0));
            pi=timer.begin(PACK,comm);
            pack<<<edge_blocks,BLOCK,0,comm>>>(g,v,send_d);KERNEL_CHECK();timer.end(pi,comm);
            int c=timer.begin(D2H,comm);
            CUDA(cudaMemcpyAsync(send_h,send_d,g.edge*sizeof(double),cudaMemcpyDeviceToHost,comm));
            timer.end(c,comm);
        }
        //pack与严格内部节点计算可以同时执行；随后CPU发起MPI交换
        auto launch_inner=[&]()
        {
            if(g.rows>2&&g.cols>2)
            {
                ii=timer.begin(MAT_INTERIOR,compute);
                interior<<<blocks,BLOCK,0,compute>>>(g,Q,v,Ap);KERNEL_CHECK();timer.end(ii,compute);
            }
        };
        if(overlap_enabled||!exchange)launch_inner();
        if(exchange)
        {
            CUDA(cudaStreamSynchronize(comm)); // 只等待发送缓冲区，不等待内部计算
            double start=now();
            MPI_Request req;
            MPI_Ineighbor_alltoallv(send_h,host.counts,host.offsets,MPI_DOUBLE,recv_h,host.counts,host.offsets,MPI_DOUBLE,cart_comm,&req);
            double w=now();MPI_Wait(&req,MPI_STATUS_IGNORE);
            tm.t[MPI_WAIT]+=now()-w;tm.t[MPI_NEIGHBOR]+=now()-start;
            int e=timer.begin(H2D,comm);
            CUDA(cudaMemcpyAsync(recv_d,recv_h,g.edge*sizeof(double),cudaMemcpyHostToDevice,comm));
            timer.end(e,comm);
            ui=timer.begin(UNPACK,comm);
            unpack<<<edge_blocks,BLOCK,0,comm>>>(g,v,recv_d);KERNEL_CHECK();timer.end(ui,comm);
            CUDA(cudaEventRecord(halo_ready,comm));CUDA(cudaStreamWaitEvent(compute,halo_ready,0));
            if(!overlap_enabled)launch_inner();
            timer.overlaps.push_back({pi,ii,ui,ready});
        }
        int e=timer.begin(MAT_EDGE,compute);
        boundary<<<edge_blocks,BLOCK,0,compute>>>(g,Q,v,Ap);KERNEL_CHECK();timer.end(e,compute);
    }
    void download(vector<double>& out)
    {
        // 最终拷贝不在 solve 计时内。大数组用同步 copy，避免额外一份 pinned host vector。
        out.resize(host.size);
        double start=now();
        CUDA(cudaMemcpy(out.data(),x,host.size*sizeof(double),cudaMemcpyDeviceToHost));
        tm.t[D2H]+=now()-start;
    }
    void release()
    {
        Scope w(tm,CLEANUP);
        CUDA(cudaStreamSynchronize(compute));CUDA(cudaStreamSynchronize(comm));timer.collect();
        double* ptr[]={Q,B,D,x,r,z,p,Ap,old,send_d,recv_d};
        for(double* a:ptr)CUDA(cudaFree(a));
        CUDA(cudaFree(partials));CUDA(cudaFree(result));CUDA(cudaFreeHost(send_h));
        CUDA(cudaFreeHost(recv_h));CUDA(cudaFreeHost(scalar_h));
        timer.release();CUDA(cudaEventDestroy(ready));CUDA(cudaEventDestroy(halo_ready));
        CUDA(cudaStreamDestroy(compute));CUDA(cudaStreamDestroy(comm));
    }
};
saveresult solve(Device& d,long long limit)
{
    double predot=0.,dd=numeric_limits<double>::infinity(),Jprev=0.;
    long long iter=0,restarts=0;bool restart=false,failed=false;
    while(dd>=delta&&iter<limit){
        int e=d.timer.begin(PRECOND,d.compute);
        precond<<<d.blocks,BLOCK,0,d.compute>>>(d.g,d.D,d.r,d.z,d.partials);KERNEL_CHECK();d.timer.end(e,d.compute);
        Pair l=d.reduce(PRECOND);double rho=0.;sum_all(&l.a,&rho,1,d.tm);
        if(!(rho>0.)||!std::isfinite(rho))
        {
            // 精确零残差：无需执行 alpha=0/0。初始解就是精确解时 dd=0。
            if(rho==0.){dd=0.;break;}
            if(myrank==0)cerr<<"Invalid rho at iteration "<<iter+1<<": "<<rho<<"\n";
            failed=true;break;
        }
        bool fresh=iter==0||restart;
        double beta=fresh?0.:rho/predot;
        e=d.timer.begin(DIRECTION,d.compute);
        direction<<<d.blocks,BLOCK,0,d.compute>>>(d.g,d.z,d.p,beta,fresh);KERNEL_CHECK();d.timer.end(e,d.compute);
        restart=false;
        d.gonge(d.p);
        e=d.timer.begin(DOT,d.compute);
        neiji_gpu<<<d.blocks,BLOCK,0,d.compute>>>(d.g,d.p,d.Ap,d.partials);KERNEL_CHECK();d.timer.end(e,d.compute);
        l=d.reduce(DOT);double pAp=0.;sum_all(&l.a,&pAp,1,d.tm);
        double alpha=rho/pAp;
        if(!(pAp>0.)||!std::isfinite(pAp)||!std::isfinite(alpha)){
            if(myrank==0)cerr<<"PCG breakdown at iteration "<<iter+1<<": rho="<<rho<<" pAp="<<pAp<<" alpha="<<alpha<<"\n";
            failed=true;break;
        }
        e=d.timer.begin(UPDATE,d.compute);
        update<<<d.blocks,BLOCK,0,d.compute>>>(d.g,d.B,d.x,d.old,d.r,d.p,d.Ap,alpha,d.partials);KERNEL_CHECK();d.timer.end(e,d.compute);
        l=d.reduce(UPDATE);double local[2]={l.a,l.b},global[2]={};
        sum_all(local,global,2,d.tm);
        dd=sqrt(global[0]);double J=-.5*global[1];++iter;
        // 与优化后的 MPI+OpenMP 相同：J=-0.5(B+r,x)，r=B-Ax。
        // 正常迭代仅一次矩阵向量乘、三次全局归约。

        double jtol=1e-10*max(1.,abs(Jprev));
        if(!std::isfinite(dd)||!std::isfinite(J)||J>Jprev+jtol)
        {
            e=d.timer.begin(RESTORE,d.compute);
            restore<<<d.blocks,BLOCK,0,d.compute>>>(d.g,d.x,d.old);KERNEL_CHECK();d.timer.end(e,d.compute);
            d.gonge(d.x);
            e=d.timer.begin(RESIDUAL,d.compute);
            residual<<<d.blocks,BLOCK,0,d.compute>>>(d.g,d.B,d.Ap,d.x,d.r,d.partials);KERNEL_CHECK();d.timer.end(e,d.compute);
            l=d.reduce(RESIDUAL);double Brx=0.;sum_all(&l.a,&Brx,1,d.tm);
            Jprev=-.5*Brx;predot=0.;restart=true;dd=numeric_limits<double>::infinity();++restarts;continue;
        }
        Jprev=J;predot=rho;
    }
    return {iter,restarts,dd,!failed&&dd<delta};
}
int choose_gpu(int& sms)
{
    MPI_Comm local;MPI_Comm_split_type(MPI_COMM_WORLD,MPI_COMM_TYPE_SHARED,myrank,MPI_INFO_NULL,&local);
    int lr,ln,ng=0;MPI_Comm_rank(local,&lr);MPI_Comm_size(local,&ln);
    CUDA(cudaGetDeviceCount(&ng));
    if(ng<1){cerr<<"No visible GPU\n";abort_all();}
    // LSF 有时给每个 myrank 独立 CUDA_VISIBLE_DEVICES；有时所有 local ranks 共享列表。
    int dev=ng==1?0:lr;
    if(dev>=ng){cerr<<"Not enough visible GPUs for local ranks\n";abort_all();}
    CUDA(cudaSetDevice(dev));CUDA(cudaFree(0));
    char bus[32]={};CUDA(cudaDeviceGetPCIBusId(bus,sizeof(bus),dev));
    vector<char> ids(size_t(ln)*sizeof(bus));
    MPI_Allgather(bus,sizeof(bus),MPI_CHAR,ids.data(),sizeof(bus),MPI_CHAR,local);
    for(int k=0;k<ln;++k)for(int j=k+1;j<ln;++j)
        if(strcmp(ids.data()+k*sizeof(bus),ids.data()+j*sizeof(bus))==0)
        {
            cerr<<"Multiple MPI ranks selected same GPU; check LSF GPU reservation/CUDA_VISIBLE_DEVICES\n";abort_all();
        }
    MPI_Comm_free(&local);
    cudaDeviceProp prop;CUDA(cudaGetDeviceProperties(&prop,dev));
    if(prop.major<3||(prop.major==3&&prop.minor<5)){cerr<<"GPU requires CC>=3.5\n";abort_all();}
    sms=prop.multiProcessorCount;
    cout<<"Rank "<<myrank<<" GPU "<<prop.name<<" PCI "<<bus<<" local index "<<dev<<"\n";
    return dev;
}
int main(int argc,char** argv)
{
    double entry=wall_now();MPI_Init(&argc,&argv);double mpi_init=wall_now()-entry;
    double whole=now();Timing tm;
    MPI_Comm_rank(MPI_COMM_WORLD,&myrank);MPI_Comm_size(MPI_COMM_WORLD,&nprocs);
    Options opt;
    if(!options(argc,argv,opt)||nprocs>2||!Choose())
    {
        if(myrank==0)cerr<<"Usage: mpirun -np 1|2 ./cudalxr M N [--metrics-only] [--max-iter K] [--no-overlap] [--output DIR]\n";
        abort_all();
    }
    double start=now();int sms=0;choose_gpu(sms);
    int dims[2]={P1,P2},periods[2]={0,0};
    MPI_Cart_create(MPI_COMM_WORLD,2,dims,periods,1,&cart_comm);MPI_Comm_rank(cart_comm,&myrank);
    geometry();shuju problem=Region();
    tm.t[INIT_RUNTIME]=now()-start;
    if(opt.dir.empty())opt.dir="result_cuda_M"+to_string(M)+"_N"+to_string(N)+"_P"+to_string(nprocs);
    if(!folder(opt.dir))abort_all();
    Device data(problem,tm,sms,!opt.no_overlap);data.init();
    double fmaxgpu=0.,fmingpu=0.;
    MPI_Allreduce(&data.gpu_fraction,&fmaxgpu,1,MPI_DOUBLE,MPI_MAX,cart_comm);
    MPI_Allreduce(&data.gpu_fraction,&fmingpu,1,MPI_DOUBLE,MPI_MIN,cart_comm);
    long long limit=iteration_limit(opt);
    if(myrank==0)cout<<"2D process grid: "<<P1<<" x "<<P2<<"\nGPU ranks: "<<nprocs<<"\n";
    barrier();start=now();saveresult res=solve(data,limit);barrier();tm.t[SOLVE]=now()-start;
    bool ok=true;
    if(!opt.metrics)
    {
        vector<double> x;data.download(x);
        {Scope w(tm,OUTPUT);ok=savelocal(opt.dir,problem,x.data());}
    }
    ok=all_success(ok);data.release();
    {Scope cleanup(tm,CLEANUP);CUDA(cudaDeviceReset());}
    barrier();tm.t[TOTAL]=now()-whole;
    bool report_ok=saveglo(opt.dir,"MPI+CUDA",1,res,tm,opt.metrics,limit,fmaxgpu,fmingpu,!opt.no_overlap);
    double final_start=wall_now();MPI_Comm_free(&cart_comm);MPI_Finalize();
    double end=wall_now();bool life_ok=lifecycle(opt.dir,mpi_init,end-final_start,end-entry);
    return ok&&report_ok&&life_ok&&(res.converged||(opt.limit&&res.iter==limit&&std::isfinite(res.dd)))?0:1;
}
