#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
using namespace std;
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>
#include <omp.h>

//12  D={(x,y): x^2-4y^2>1, 1<x<3}。
//真实F=1、Q=0，虚拟F=0、Q=1/eps^2。
int M=0, N=0;
int thread=0;

double X1=0.0,X2=4.0;
double Y1=-2.0,Y2=2.0;
double h1=0.0,h2=0.0,eps=0.0;//主函数中设max(h1,h2)^2
double v0(double x,double y){return sin(x+y);}//φ

int index(int i,int j,int n) {return i*n + j;}

double tiaodai(double x,double y_bot, double y_top)//条带在真实区域的长度
{
    if(x<=1.0 || x>=3.0 || y_bot>=y_top) return 0.0;
    const double y=0.5*sqrt(max(0.0, x*x - 1.0));
    const double a=max(y_bot,-y);
    const double b=min(y_top,y);
    return max(0.0,b-a);
}

constexpr int as = 200;//每个网格小格沿x方向的积分条带数，越大面积近似通常越精细
double cell(double x_left,double x_right,double y_bot, double y_top)
{
    const double xa =max(x_left, X1);//剪裁left
    const double xb =min(x_right,X2);
    const double ya =max(y_bot,Y1);
    const double yb =min(y_top,Y2);
    if(xa>=xb || ya>=yb) {return 0.0;}
    const double dx=(xb - xa) /as;//积分宽度
    double area=0.0;
    for(int q=0; q<as; ++q)
    {
        const double x=xa+(q+0.5)*dx;
        area += tiaodai(x,ya,yb)*dx;
    }
    return area;
}

struct shuju{vector<double> Q,F,rhs,diagonal;};
void diedai(shuju& problem)
{
    const int im=M-1, in=N-1;
    const int nm=im*in; // 内部未知数总数
    //为所有内部节点分配数组并清零assign(n,value)表示长度n且初值均为value。
    problem.Q.assign(nm,0.0);
    problem.F.assign(nm,0.0);
    problem.rhs.assign(nm,0.0);
    problem.diagonal.assign(nm,0.0);

    const double c=h1*h2;

    //两层循环可以分给多线程计算；collapse(2)ij合并循环，static均匀分配迭代。
    #pragma omp parallel for collapse(2) schedule(static)
    for(int i=0; i<im; ++i)
    {
        for (int j=0; j<in; ++j)
        {
            const int k = index(i,j,in);
            const int gi = i+1, gj = j+1;//节点比坐标号+1
            const double xc= X1 + gi*h1;
            const double yc = Y1 + gj*h2;
            const double area =cell(xc - 0.5*h1, xc+0.5 * h1,yc - 0.5*h2, yc + 0.5 * h2);
            const double bizhi= min(1.0,max(0.0, area/c));

            problem.F[k]=bizhi;//这里其实是有一个*1 f
            problem.Q[k]=(1.0 - bizhi)/(eps*eps);

            problem.diagonal[k] = 2.0/(h1*h1) + 2.0/(h2*h2)+ problem.Q[k];//Dw差分算子

            double b=problem.F[k]+problem.Q[k] * v0(xc,yc);//F+Qw

            //处理边界，v=v0
            if (gi==1) b += v0(X1, yc) / (h1*h1);
            if (gi==M-1) b += v0(X2, yc) / (h1*h1);
            if (gj==1) b += v0(xc, Y1) / (h2*h2);
            if (gj==N-1) b += v0(xc, Y2) / (h2*h2);
            problem.rhs[k]=b;
        }
    }
}

void gonge(const shuju& problem,const vector<double>& x,vector<double>& Ax,vector<double>& halo)
{//共轭梯度用的
    const int im = M-1, in = N-1;
    const int stride = in + 2;//halo数组每一行包含左右两个虚拟边框
    halo.assign((im + 2) * stride, 0.0);//每次将整圈halo边框清零
    //把原来只含内部未知数的一维向量，复制到带一圈零边框的二维存储中。
    #pragma omp parallel for collapse(2) schedule(static)
    for(int i=0; i<im; ++i)
        for(int j=0; j<in; ++j)
            halo[(i + 1) * stride + (j + 1)] = x[index(i,j,in)];

    Ax.resize(x.size());
    #pragma omp parallel for collapse(2) schedule(static)
    for(int i=0; i<im; ++i)
    {
        for(int j=0; j<in; ++j)
        {
            const int k = index(i,j,in);
            const int hk = (i + 1) * stride + (j + 1);//当前内部点在halo数组中的位置
            const double cen= halo[hk];
            const double left=halo[hk - stride];
            const double right=halo[hk + stride];
            const double bot=halo[hk - 1];
            const double top=halo[hk + 1];
            Ax[k] = (2.0*cen-left-right)/(h1*h1)+(2.0*cen-bot-top)/(h2*h2)+problem.Q[k]*cen;
        }
    }
}

double neiji(const vector<double>& a, const vector<double>& b)
{
    double sum=0.0;
    #pragma omp parallel for reduction(+:sum) schedule(static)
    for (int i=0; i< static_cast<int>(a.size()); ++i){sum+=a[i]*b[i];}
    return sum;
}

constexpr double delta = 2e-5;//自选delta
//Aw=rhs
void solve(const shuju& problem,vector<double>& x)
{
    const int nm = (M - 1) * (N - 1);
    x.assign(nm, 0.0);//x是当前解w，初始近似w^(0)=0初始残差r=rhs-Ax=rhs

    vector<double> r = problem.rhs, z(nm), p(nm), Ap(nm), xed(nm);
    vector<double> halo;//复用halo缓冲区，存放带零边框的临时网格
    double r0=0.0;
    bool dire=false;//判断是否需要重新开始方向
    int renum=0;//统计重启次数
    double dd=numeric_limits<double>::infinity();//解无穷大
    const int max_iter =max(1, nm);
    int k=0; //已执行的迭代步数

    //cout << "迭代次数\t解变化范数\tJ(w)\n";
    //cout << "------——\t---------\t----\n";

    gonge(problem,x,Ap,halo);//J(w)=0.5(Aw,w)-(rhs,w) 初值w=0，J=0
    double j0 = 0.5*neiji(x,Ap)-neiji(problem.rhs, x);

    while (dd>=delta && k<max_iter)
    {
        #pragma omp parallel for schedule(static)
        for (int i=0; i<nm; ++i) {z[i]=r[i]/problem.diagonal[i];}//Dz=r第一次迭代，根据他找方向
        const double rho=neiji(r, z);
        if (k==0 || dire)//第一次
        {
            p=z;
            dire=false;
        }
        else
        {
            const double beta=rho/r0;
            #pragma omp parallel for schedule(static)
            for (int i=0; i<nm; ++i) p[i]=z[i]+beta*p[i];
        }

        gonge(problem,p,Ap,halo);
        const double pAp=neiji(p, Ap);
        // 正定矩阵应使(p,Ap)>0；否则步长公式无效，停止以避免错误除法。
        //if (!(pAp > 0.0) || !isfinite(pAp)) {
        //    cerr << "(p,Ap)非正或无效，共轭梯度法停止。\n";
        //    break;
        //}
        const double alpha=rho / pAp;//当前搜索方向上的步长
        xed = x;
        #pragma omp parallel for schedule(static)
        for (int i=0; i<nm; ++i)
        {
            x[i]+= alpha*p[i];
            r[i]-= alpha*Ap[i];
        }
        dd=0.0;
        #pragma omp parallel for reduction(+:dd) schedule(static)
        for (int i=0; i<nm; ++i)
        {
            const double d = x[i]-xed[i];
            dd += d*d;
        }
        dd =sqrt(h1*h2*dd);//相邻两次解的变化量，残差的公式
        ++k;
        gonge(problem,x,Ap,halo);


    //确认单调性
        const double J = 0.5 * neiji(x, Ap)- neiji(problem.rhs, x);
        //1e-12是自设置的容差
        const double jj = 1e-10*max(1.0,abs(j0));
        if (J > j0+jj)
        {
            //若J上升，退回上一次保持单调的解，重新计算
            x = xed;
            gonge(problem, x, Ap, halo);
            #pragma omp parallel for schedule(static)
            for (int i=0; i<nm; ++i) r[i] = problem.rhs[i] - Ap[i];
            r0= 0.0;
            dire = true;
            dd= numeric_limits<double>::infinity();
            ++renum;
            cout<< "J 上升，退回上次并完成第 "<< renum << " 次重启\n";
            //if (renum >= 5)
            //{
            //    cerr << "J 连续无法保持单调，重启 5 次后停止。\n";
            //    break;
            //}
            continue;
        }
        j0=J;
        r0=rho;

        //if (k % 100 == 0 || dd < 10.0 * delta)
        //{
        //    cout << k << "\t" << scientific << dd<< "\t" << J << "\n";
        //}
    }

    cout << "迭代步数：" << k << "\n";
    //cout << "末范数：" << scientific << dd << "\n";
    if (dd<delta)cout << "小于 delta=" << delta << "，完成\n";
    else if (k >= max_iter) cout << "结果未收敛\n";
}

//将最终解写成文本表格：每行是一个网格点的x、y、数值；矩形外边界取v0。
bool save_solution(const vector<double>& solution, const char* filename)
{
    FILE* file = fopen(filename, "w");
    if (file == nullptr)
    {
        cerr << "无法创建结果文件：" << filename << "\n";
        return false;
    }
    fprintf(file, "# M N X1 X2 Y1 Y2\n%d %d %.17g %.17g %.17g %.17g\n",M, N, X1, X2, Y1, Y2);
    fprintf(file, "# x y solution\n");
    for (int i = 0; i <= M; ++i)
    {
        const double x = X1 + i * h1;
        for (int j = 0; j <= N; ++j)
        {
            const double y = Y1 + j * h2;
            double value = v0(x, y);
            if (i > 0 && i < M && j > 0 && j < N)
                value = solution[index(i - 1, j - 1, N - 1)];
            fprintf(file, "%.17g %.17g %.17g\n", x, y, value);
        }
    }
    const bool ok = (fclose(file) == 0);
    return ok;
}

int main()
{
    cout << "M：";
    cin >> M;
    cout << "N：";
    cin >> N;
    cout << "openmp线程数：";
    cin >> thread;
    omp_set_num_threads(thread);

    h1 = (X2 - X1) / M;
    h2 = (Y2 - Y1) / N;
    const double h = max(h1, h2);
    eps = h* h;
    shuju problem;
    diedai(problem);
    vector<double> solution;
    const double start = omp_get_wtime();//读取求解开始时刻只计solve的时间
    solve(problem,solution);
    const double elapsed = omp_get_wtime() - start;
    cout << "求解耗时：" <<elapsed<< " s\n";
    if (save_solution(solution, "solution.txt"))
        cout << "最终解已保存到 solution.txt\n";
    else
        return 1;
    return 0;
}






















//if (!solution.empty())
//    {
//        const auto bounds = minmax_element(solution.begin(), solution.end());
//        cout << "内部网格解的范围：[" << *bounds.first << ", "<< *bounds.second << "]\n";
//    }
//
//    ofstream out("solution_variant12.txt");
//    if (!out) {
//        cerr << "无法创建 solution_variant12.txt。\n";
//        return 1;
//    }
//    // 以科学计数法写数，保留15位有效数字，避免输出时过早舍入。
//    out << scientific << setprecision(15);
//    // 首行元数据：M、N以及矩形四条边坐标，供绘图程序还原网格。
//    out << M << " " << N << " " << X1 << " " << X2 << " " << Y1 << " " << Y2 << "\n";
//    // 写出全网格：矩形边界直接写 v0；内部节点写共轭梯度所得解。
//    // 真实边界 γ 是矩形内部的界面，不是输出网格的外框。
//    for (int i = 0; i <= M; ++i) {
//        const double x = X1 + i * h1;
//        for (int j = 0; j <= N; ++j) {
//            const double y = Y1 + j * h2;
//            double value = v0(x, y);
//            if (i > 0 && i < M && j > 0 && j < N) {
//                // 内部节点的整体网格下标比内部向量下标各大1，因此传入(i-1,j-1)。
//                value = solution[index(i - 1, j - 1, N - 1)];
//            }
//            out << x << " " << y << " " << value << "\n";
//        }
//    }
//    cout << "解已保存到 solution_variant12.txt\n";
