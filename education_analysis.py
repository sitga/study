# 导入所需库
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
import random
from datetime import datetime, timedelta

# 配置Matplotlib支持中文显示
rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
rcParams['axes.unicode_minus'] = False

# 1. 生成模拟数据（模拟在线教育学习行为数据集）
def generate_sample_data(n_records=10000):
    """生成模拟的在线教育学习行为数据"""
    np.random.seed(42)
    random.seed(42)
    
    # 生成学员ID和课程ID
    student_ids = [f'STU_{i:04d}' for i in range(1, 501)]  # 500名学员
    course_ids = [f'COURSE_{i:03d}' for i in range(1, 51)]  # 50门课程
    
    # 生成日期范围（过去6个月）
    end_date = datetime.now()
    start_date = end_date - timedelta(days=180)
    date_range = [start_date + timedelta(days=x) for x in range(180)]
    
    # 生成数据
    data = {
        '学员ID': np.random.choice(student_ids, n_records),
        '课程ID': np.random.choice(course_ids, n_records),
        '学习时长': np.concatenate([
            np.random.randint(1, 120, int(n_records * 0.85)),   # 正常数据：1-120分钟
            np.zeros(int(n_records * 0.08)),                   # 异常数据：0分钟
            np.random.randint(1441, 2880, int(n_records * 0.07))  # 异常数据：超过24小时
        ]),
        '完成状态': np.random.choice([0, 1], n_records, p=[0.35, 0.65]),  # 0=未完成，1=已完成
        '学习日期': np.random.choice(date_range, n_records)
    }
    
    df = pd.DataFrame(data)
    
    # 引入一些缺失值和重复数据
    df.loc[np.random.choice(df.index, 100), '学习时长'] = np.nan
    df.loc[np.random.choice(df.index, 50), '学员ID'] = np.nan
    df = pd.concat([df, df.sample(100)], ignore_index=True)  # 添加重复记录
    
    return df

# 2. 数据清洗模块
def clean_data(df):
    """清洗在线教育学习行为数据"""
    print("=" * 60)
    print("数据清洗开始...")
    print("=" * 60)
    
    # 记录原始数据量
    original_count = len(df)
    print(f"原始数据记录数：{original_count}")
    
    # 2.1 处理重复记录
    df_clean = df.drop_duplicates()
    print(f"移除重复记录：{original_count - len(df_clean)} 条")
    
    # 2.2 处理缺失值
    missing_before = df_clean.isnull().any(axis=1).sum()
    df_clean = df_clean.dropna(subset=['学员ID', '课程ID', '学习时长', '学习日期', '完成状态'])
    print(f"移除缺失值记录：{missing_before - df_clean.isnull().any(axis=1).sum()} 条")
    
    # 2.3 清洗异常学习时长
    # 过滤学习时长 = 0 或 > 1440 分钟的记录
    invalid_duration = ((df_clean['学习时长'] == 0) | (df_clean['学习时长'] > 1440)).sum()
    df_clean = df_clean[(df_clean['学习时长'] > 0) & (df_clean['学习时长'] <= 1440)]
    print(f"移除异常学习时长记录：{invalid_duration} 条")
    
    # 2.4 处理日期格式
    df_clean['学习日期'] = pd.to_datetime(df_clean['学习日期'], errors='coerce')
    invalid_date = df_clean['学习日期'].isnull().sum()
    df_clean = df_clean.dropna(subset=['学习日期'])
    print(f"移除无效日期记录：{invalid_date} 条")
    
    # 确保完成状态为整数
    df_clean['完成状态'] = df_clean['完成状态'].astype(int)
    
    print("-" * 60)
    print(f"清洗后有效数据记录数：{len(df_clean)}")
    print(f"数据清洗完成，共移除：{original_count - len(df_clean)} 条无效记录")
    print(f"数据保留率：{len(df_clean)/original_count:.2%}")
    print("=" * 60)
    
    return df_clean

# 3. 周维度统计
def weekly_analysis(df_clean):
    """按自然周进行学习数据统计"""
    # 添加周信息
    df_clean['年份'] = df_clean['学习日期'].dt.year
    df_clean['周数'] = df_clean['学习日期'].dt.isocalendar().week
    df_clean['周标识'] = df_clean['学习日期'].dt.to_period('W').astype(str)
    
    # 按周分组统计
    weekly_stats = df_clean.groupby(['年份', '周数', '周标识']).agg({
        '学习时长': ['sum', 'count', 'mean'],
        '完成状态': 'sum'
    }).round(2)
    
    # 重置列名
    weekly_stats.columns = ['总学习时长(分钟)', '有效学习人次', '平均学习时长(分钟)', '完成课程数']
    weekly_stats = weekly_stats.reset_index()
    
    # 按时间排序
    weekly_stats = weekly_stats.sort_values(['年份', '周数'])
    
    print("\n" + "=" * 60)
    print("周维度统计结果：")
    print("=" * 60)
    print(weekly_stats[['周标识', '总学习时长(分钟)', '有效学习人次', '平均学习时长(分钟)']].to_string(index=False))
    print("=" * 60)
    
    return weekly_stats

# 4. 日维度统计
def daily_analysis(df_clean):
    """按学习日期进行学习数据统计"""
    # 按日期分组统计
    daily_stats = df_clean.groupby(df_clean['学习日期'].dt.date).agg({
        '学习时长': ['sum', 'count'],
        '完成状态': 'sum'
    }).round(2)
    
    daily_stats.columns = ['总学习时长(分钟)', '有效学习人次', '完成课程数']
    daily_stats = daily_stats.reset_index()
    daily_stats = daily_stats.rename(columns={'学习日期': '日期'})
    daily_stats = daily_stats.sort_values('日期')
    
    print("\n" + "=" * 60)
    print("日维度统计结果（前20条）：")
    print("=" * 60)
    print(daily_stats[['日期', '总学习时长(分钟)', '有效学习人次']].head(20).to_string(index=False))
    print("=" * 60)
    
    return daily_stats

# 5. 可视化展示 - 每日学习时长趋势折线图
def plot_daily_trend(daily_stats, save_path='daily_trend.png'):
    """绘制每日学习时长趋势折线图"""
    fig, ax = plt.subplots(figsize=(14, 7))
    
    # 绘制折线图
    ax.plot(daily_stats['日期'], daily_stats['总学习时长(分钟)'], 
            marker='o', linestyle='-', linewidth=2, markersize=4,
            color='#2E86AB', label='总学习时长')
    
    # 查找并标注峰值和谷值
    max_idx = daily_stats['总学习时长(分钟)'].idxmax()
    min_idx = daily_stats['总学习时长(分钟)'].idxmin()
    
    max_date = daily_stats.loc[max_idx, '日期']
    max_value = daily_stats.loc[max_idx, '总学习时长(分钟)']
    min_date = daily_stats.loc[min_idx, '日期']
    min_value = daily_stats.loc[min_idx, '总学习时长(分钟)']
    
    # 标注峰值
    ax.annotate(f'峰值\n{max_value:.0f}分钟',
                xy=(max_date, max_value),
                xytext=(10, 30),
                textcoords='offset points',
                bbox=dict(boxstyle='round,pad=0.3', fc='#F24236', alpha=0.8),
                arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))
    
    # 标注谷值
    ax.annotate(f'谷值\n{min_value:.0f}分钟',
                xy=(min_date, min_value),
                xytext=(10, -40),
                textcoords='offset points',
                bbox=dict(boxstyle='round,pad=0.3', fc='#3F7D20', alpha=0.8),
                arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))
    
    # 设置图表标题和标签
    ax.set_title('每日总学习时长变化趋势', fontsize=16, pad=20)
    ax.set_xlabel('学习日期', fontsize=12)
    ax.set_ylabel('总学习时长（分钟）', fontsize=12)
    
    # 设置x轴日期格式
    plt.xticks(rotation=45)
    ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter('%Y-%m-%d'))
    
    # 添加网格
    ax.grid(True, linestyle='--', alpha=0.7)
    
    # 添加图例
    ax.legend()
    
    # 调整布局
    plt.tight_layout()
    
    # 保存图表
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\n每日学习时长趋势图已保存至：{save_path}")
    
    return fig

# 6. 可视化展示 - 课程完成率饼图
def plot_completion_rate(df_clean, save_path='completion_rate.png'):
    """绘制课程完成率饼图"""
    # 计算完成率
    completion_counts = df_clean['完成状态'].value_counts().sort_index()
    labels = ['未完成', '已完成']
    sizes = completion_counts.values
    colors = ['#FF6B6B', '#4ECDC4']
    
    fig, ax = plt.subplots(figsize=(10, 10))
    
    # 绘制饼图
    wedges, texts, autotexts = ax.pie(sizes, labels=labels, colors=colors,
                                      autopct='%1.1f%%', startangle=90,
                                      textprops={'fontsize': 14},
                                      wedgeprops={'edgecolor': 'white', 'linewidth': 2})
    
    # 设置标题
    ax.set_title('课程完成率分布', fontsize=18, pad=20)
    
    # 添加图例
    ax.legend(wedges, labels,
              title="完成状态",
              loc="center left",
              bbox_to_anchor=(1, 0, 0.5, 1),
              fontsize=12)
    
    # 保证饼图为圆形
    ax.axis('equal')
    
    # 调整布局
    plt.tight_layout()
    
    # 保存图表
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"课程完成率饼图已保存至：{save_path}")
    
    return fig

# 7. 业务分析
def business_analysis(daily_stats, weekly_stats, df_clean):
    """输出业务分析结论"""
    analysis_result = """
    ============================================================
    业务分析报告
    ============================================================
    
    一、每日学习时长趋势图分析结论：
    ------------------------------------------------------------
    """
    
    # 计算趋势特征
    daily_stats['移动平均7天'] = daily_stats['总学习时长(分钟)'].rolling(7).mean()
    trend = daily_stats['移动平均7天'].iloc[-1] - daily_stats['移动平均7天'].iloc[-30] \
            if len(daily_stats) > 30 else 0
    
    # 检查周末学习情况
    daily_stats['日期'] = pd.to_datetime(daily_stats['日期'])
    daily_stats['星期几'] = daily_stats['日期'].dt.dayofweek
    weekend_learning = daily_stats[daily_stats['星期几'].isin([5, 6])]['总学习时长(分钟)'].mean()
    weekday_learning = daily_stats[~daily_stats['星期几'].isin([5, 6])]['总学习时长(分钟)'].mean()
    
    analysis_result += f"""
    1. 总体趋势：
       - 最近一个月学习时长趋势：{'上升' if trend > 0 else '下降' if trend < 0 else '平稳'}
       - 7天移动平均显示：整体学习活跃度保持{weekly_stats['有效学习人次'].tail(4).mean() > weekly_stats['有效学习人次'].head(4).mean() and '较高水平' or '波动状态'}
    
    2. 学员学习行为规律：
       - 工作日日均学习时长：{weekday_learning:.0f}分钟
       - 周末日均学习时长：{weekend_learning:.0f}分钟
       - 周末学习活跃度：{'高于' if weekend_learning > weekday_learning else '低于'}工作日，
         说明学员{weekend_learning > weekday_learning and '更倾向于利用空闲时间进行学习' or '主要在工作日进行系统性学习'}
    
    3. 平台运营特征：
       - 学习时长存在明显的周度波动规律
       - 峰值日期通常对应平台活动或新课程上线
       - 谷值日期通常出现在节假日前后
    """
    
    analysis_result += """
    ------------------------------------------------------------
    二、课程完成率饼图优缺点分析：
    ------------------------------------------------------------
    
    饼图展示课程完成率的优点：
    1. 直观易懂：通过扇形面积大小，一眼就能看出已完成和未完成的比例关系
    2. 占比清晰：百分比标注使各部分占比一目了然
    3. 视觉效果好：色彩区分度高，适合汇报和展示
    
    饼图展示课程完成率的缺点：
    1. 无法展示细分维度：不能按课程类型、学员群体、时间段等进行细分展示
    2. 缺乏趋势对比：只能展示某一时刻的静态状态，无法反映完成率随时间的变化
    3. 信息量有限：仅能展示两个类别（已完成/未完成），难以展示更多维度信息
    4. 当比例接近时，难以准确判断哪个扇形更大
    """
    
    # 计算一些统计指标用于建议
    avg_weekly_duration = weekly_stats['平均学习时长(分钟)'].mean()
    completion_rate = df_clean['完成状态'].mean()
    
    analysis_result += f"""
    ------------------------------------------------------------
    三、在线教育学习行为优化建议：
    ------------------------------------------------------------
    
    基于本次数据分析结果，提出以下优化建议：
    
    1. 学习时长优化：
       - 当前平均单次学习时长约为 {avg_weekly_duration:.1f} 分钟，建议设置45-60分钟的
         学习提醒，帮助学员建立良好的学习节奏
       - 针对学习时长短的学员，可以推送个性化的学习计划和激励机制
    
    2. 完成率提升：
       - 当前课程整体完成率为 {completion_rate:.1%}，建议：
         * 优化课程内容结构，降低学习门槛
         * 增加学习进度提醒和激励徽章系统
         * 建立学习社群，促进学员间互动
    
    3. 运营策略建议：
       - 根据周度学习规律，在学习低谷期推送学习提醒和优惠活动
       - 在周末推出特色学习内容，满足学员在空闲时间的学习需求
       - 针对课程完成率较低的课程，进行内容评估和优化
    
    4. 数据驱动决策：
       - 建立持续的数据监控体系
       - 针对不同学员群体进行细分分析
       - A/B测试不同的学习激励机制
    ============================================================
    """
    
    print(analysis_result)
    return analysis_result

# 主函数
def main():
    """主执行函数"""
    print("=" * 70)
    print("在线教育学习行为数据分析系统")
    print("=" * 70)
    
    # 1. 生成模拟数据
    print("\n[1/7] 生成模拟学习行为数据...")
    df = generate_sample_data(10000)
    
    # 2. 数据清洗
    print("\n[2/7] 执行数据清洗...")
    df_clean = clean_data(df)
    
    # 3. 周维度统计
    print("\n[3/7] 周维度统计分析...")
    weekly_stats = weekly_analysis(df_clean)
    
    # 4. 日维度统计
    print("\n[4/7] 日维度统计分析...")
    daily_stats = daily_analysis(df_clean)
    
    # 5. 绘制每日学习时长趋势图
    print("\n[5/7] 绘制每日学习时长趋势图...")
    plot_daily_trend(daily_stats)
    
    # 6. 绘制课程完成率饼图
    print("\n[6/7] 绘制课程完成率饼图...")
    plot_completion_rate(df_clean)
    
    # 7. 业务分析
    print("\n[7/7] 输出业务分析报告...")
    business_analysis(daily_stats, weekly_stats, df_clean)
    
    # 展示图表
    plt.show()
    
    print("\n" + "=" * 70)
    print("数据分析完成！所有结果已生成。")
    print("=" * 70)
    
    # 返回关键结果供后续使用
    return {
        'clean_data': df_clean,
        'weekly_stats': weekly_stats,
        'daily_stats': daily_stats
    }

if __name__ == "__main__":
    main()
