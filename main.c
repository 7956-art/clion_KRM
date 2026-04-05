#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#define DIM 2  // 系统维度：二维系统

// 简化的卡尔曼滤波器结构体
typedef struct {
    double x[2];         // 状态向量 [x, y] - 当前的状态估计值
    double P[2][2];      // 误差协方差矩阵 - 表示状态估计的不确定性
    double Q[2][2];      // 过程噪声协方差矩阵 (Q矩阵) - 系统模型的不确定性
    double R[2][2];      // 测量噪声协方差矩阵 (R矩阵) - 传感器测量的不确定性
    int initialized;     // 初始化标志 - 0:未初始化, 1:已初始化
} SimpleKalman2D;

// 单次卡尔曼滤波处理函数
// 参数说明:
//   kf: 卡尔曼滤波器指针
//   measure_x, measure_y: 当前时刻的测量值
//   dt: 时间间隔（本简化版本中未使用，保留接口）
//   process_var: 过程方差 - 系统模型的不确定程度
//   measure_var: 测量方差 - 传感器测量的不确定程度
//   out_x, out_y: 输出参数，存储滤波后的结果
void kalman_filter_simple(SimpleKalman2D* kf,
                         double measure_x, double measure_y,
                         double dt,
                         double process_var,
                         double measure_var,
                         double* out_x, double* out_y) {

    // 步骤1: 初始化检查 - 如果是第一次调用，进行初始化
    if (!kf->initialized) {
        // 初始化状态向量：使用第一次的测量值作为初始估计
        kf->x[0] = measure_x;  // 初始x估计
        kf->x[1] = measure_y;  // 初始y估计

        // 初始化误差协方差矩阵P - 初始时对自己的估计不太确定
        kf->P[0][0] = 1.0;  // x的初始方差
        kf->P[0][1] = 0.0;  // x和y的初始协方差
        kf->P[1][0] = 0.0;  // y和x的初始协方差
        kf->P[1][1] = 1.0;  // y的初始方差

        // 初始化过程噪声协方差矩阵Q - 表示系统模型的不确定性
        kf->Q[0][0] = process_var;  // x方向过程噪声方差
        kf->Q[0][1] = 0.0;          // x和y过程噪声不相关
        kf->Q[1][0] = 0.0;          // y和x过程噪声不相关
        kf->Q[1][1] = process_var;  // y方向过程噪声方差

        // 初始化测量噪声协方差矩阵R - 表示传感器测量的不确定性
        kf->R[0][0] = measure_var;  // x方向测量噪声方差
        kf->R[0][1] = 0.0;          // x和y测量噪声不相关
        kf->R[1][0] = 0.0;          // y和x测量噪声不相关
        kf->R[1][1] = measure_var;  // y方向测量噪声方差

        kf->initialized = 1;  // 设置初始化标志

        // 第一次调用直接返回测量值
        *out_x = measure_x;
        *out_y = measure_y;
        return;
    }

    // 步骤2: 预测步骤 (Prediction Step) - 基于系统模型预测下一时刻的状态
    // 在简化版本中，假设状态转移矩阵F是单位矩阵，所以状态预测不变
    // 误差协方差预测公式: P_pred = F * P * F^T + Q
    // 由于F=I，所以简化为: P_pred = P + Q
    for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 2; j++) {
            kf->P[i][j] += kf->Q[i][j];  // 更新误差协方差: P = P + Q
        }
    }

    // 步骤3: 更新步骤 (Update/Correction Step) - 使用新的测量值来修正预测

    // 3.1 计算测量残差 (Innovation)
    // 公式: y = z - H * x
    // 其中: z是测量值，H是测量矩阵（这里H=I）
    double y[2];  // 残差向量
    y[0] = measure_x - kf->x[0];  // x方向残差
    y[1] = measure_y - kf->x[1];  // y方向残差

    // 3.2 计算残差协方差矩阵S
    // 公式: S = H * P * H^T + R
    // 由于H=I，所以简化为: S = P + R
    double S[2][2];  // 残差协方差矩阵
    for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 2; j++) {
            S[i][j] = kf->P[i][j] + kf->R[i][j];
        }
    }

    // 3.3 计算卡尔曼增益K
    // 公式: K = P * H^T * S^(-1)
    // 由于H=I，所以简化为: K = P * S^(-1)

    // 3.3.1 计算S的逆矩阵
    // 对于2x2矩阵，逆矩阵公式: [a b; c d]⁻¹ = 1/(ad-bc) [d -b; -c a]
    double det = S[0][0] * S[1][1] - S[0][1] * S[1][0];  // 计算行列式

    // 检查矩阵是否可逆（行列式不为0）
    if (fabs(det) < 1e-10) {
        // 矩阵不可逆，跳过更新步骤
        *out_x = kf->x[0];
        *out_y = kf->x[1];
        return;
    }

    double inv_det = 1.0 / det;  // 行列式的倒数
    double S_inv[2][2];  // S的逆矩阵

    // 计算逆矩阵的各个元素
    S_inv[0][0] =  S[1][1] * inv_det;  // 元素(0,0): d/(ad-bc)
    S_inv[0][1] = -S[0][1] * inv_det;  // 元素(0,1): -b/(ad-bc)
    S_inv[1][0] = -S[1][0] * inv_det;  // 元素(1,0): -c/(ad-bc)
    S_inv[1][1] =  S[0][0] * inv_det;  // 元素(1,1): a/(ad-bc)

    // 3.3.2 计算卡尔曼增益K = P * S_inv
    double K[2][2];  // 卡尔曼增益矩阵
    for (int i = 0; i < 2; i++) {        // 遍历K的行
        for (int j = 0; j < 2; j++) {    // 遍历K的列
            K[i][j] = 0;  // 初始化为0
            for (int k = 0; k < 2; k++) { // 矩阵乘法：计算点积
                K[i][j] += kf->P[i][k] * S_inv[k][j];
            }
        }
    }

    // 3.4 更新状态估计
    // 公式: x = x + K * y
    // 卡尔曼增益K决定了应该相信多少测量值
    kf->x[0] = kf->x[0] + K[0][0] * y[0] + K[0][1] * y[1];  // 更新x状态
    kf->x[1] = kf->x[1] + K[1][0] * y[0] + K[1][1] * y[1];  // 更新y状态

    // 3.5 更新误差协方差
    // 公式: P = (I - K) * P
    // 反映了在考虑测量值后，我们对状态估计的不确定性降低了
    double I_minus_K[2][2] = {{1.0, 0.0}, {0.0, 1.0}};  // 单位矩阵

    // 计算 I - K
    for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 2; j++) {
            I_minus_K[i][j] -= K[i][j];
        }
    }

    // 计算新的误差协方差: P_new = (I - K) * P
    double new_P[2][2];
    for (int i = 0; i < 2; i++) {        // 遍历新P的行
        for (int j = 0; j < 2; j++) {    // 遍历新P的列
            new_P[i][j] = 0;  // 初始化为0
            for (int k = 0; k < 2; k++) { // 矩阵乘法
                new_P[i][j] += I_minus_K[i][k] * kf->P[k][j];
            }
        }
    }

    // 将新P复制回滤波器
    for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 2; j++) {
            kf->P[i][j] = new_P[i][j];
        }
    }

    // 步骤4: 返回滤波结果
    *out_x = kf->x[0];
    *out_y = kf->x[1];
}

// 测试主函数
int main() {
    // 创建卡尔曼滤波器实例
    SimpleKalman2D kf = {0};

    // 设置滤波器参数
    double dt = 1.0;             // 时间间隔
    double process_var = 0.01;   // 过程方差 - 系统模型的不确定程度
    double measure_var = 0.1;    // 测量方差 - 传感器测量的不确定程度

    // 测试数据
    double measure_x = 50.5;
    double measure_y = 60.3;

    // 输出变量
    double out_x, out_y;

    // 执行卡尔曼滤波
    kalman_filter_simple(&kf, measure_x, measure_y, dt,
                        process_var, measure_var, &out_x, &out_y);

    // 输出结果
    printf(" (%.2f, %.2f)\n", measure_x, measure_y);
    printf(" (%.2f, %.2f)\n", out_x, out_y);

    return 0;
}

// 1.初始化 第一次调用时设置初始值
//
// 2.预测状态 基于系统模型预测（简化版中状态不变）
//
// 3预测协方差 增加不确定性：P = P + Q
//
// 计算卡尔曼增益 决定相信预测还是测量：K = P * (P + R)⁻¹
//
// 更新状态 用测量值修正：x = x + K * (z - x)
//
// 更新协方差 减小不确定性：P = (I - K) * P
//
// 关键参数说明：
//
// 过程方差 (process_var)：Q矩阵的对角线元素
//
// 值大：系统变化快，滤波器响应快
//
// 值小：系统稳定，滤波器平滑效果好
//
// 测量方差 (measure_var)：R矩阵的对角线元素
//
// 值大：测量噪声大，滤波器更相信预测
//
// 值小：测量准确，滤波器更相信测量
//
// 卡尔曼增益 K：自动计算的权重
//
// 当测量准确时（R小），K接近1，信任测量
//
// 当系统稳定时（Q小），K接近0，信任预测
//
// 这个代码是纯核心的卡尔曼滤波实现，只有必要的注释，没有多余的调试输出。






