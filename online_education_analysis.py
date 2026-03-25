# -*- coding: utf-8 -*-
"""
在线教育学习行为数据分析
功能：数据清洗、周/日维度统计、可视化展示、业务分析
技术栈：Python + Pandas + Matplotlib
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def generate_sample_data():
    """
    生成在线教育学习行为示例数据集
    包含：学员ID、课程ID、学习时长、完成状态、学习日期
    同时包含各类脏数据用于演示清洗过程
    """
    np.random.seed(42)
    
    student_ids = [f'S{str(i).zfill(4)}' for i in range(1, 101)]
    course_ids = [f'C{str(i).zfill(3)}' for i in range(1, 21)]
    completion_status = ['已完成', '未完成']
    
    start_date = datetime(2024, 1, 1)
    end_date = datetime(2024, 3, 31)
    date_range = pd.date_range(start=start_date, end=end_date, freq='D')
    
    n_records = 2000
    data = {
        '学员ID': np.random.choice(student_ids, n_records),
        '课程ID': np.random.choice(course_ids, n_records),
        '学习时长': np.random.exponential(scale=60, size=n_records).astype(int),
        '完成状态': np.random.choice(completion_status, n_records, p=[0.65, 0.35]),
        '学习日期': np.random.choice(date_range, n_records)
    }
    
    df = pd.DataFrame(data)
    
    df['学习日期'] = df['学习日期'].astype(object)
    
    dirty_indices = np.random.choice(n_records, 50, replace=False)
    df.loc[dirty_indices[:10], '学习时长'] = 0
    df.loc[dirty_indices[10:15], '学习时长'] = np.random.randint(1500, 2000, 5)
    df.loc[dirty_indices[15:25], '学习时长'] = np.nan
    df.loc[dirty_indices[25:30], '学习日期'] = np.nan
    df.loc[dirty_indices[30:35], '学习日期'] = '2024-02-30'
    df.loc[dirty_indices[35:40], '学习日期'] = 'invalid_date'
    
    duplicate_indices = np.random.choice(n_records - 100, 20, replace=False)
    duplicates = df.iloc[duplicate_indices].copy()
    df = pd.concat([df, duplicates], ignore_index=True)
    
    return df


def clean_data(df):
    """
    数据清洗函数
    处理：异常学习时长、缺失值、重复记录、错误日期格式
    """
    print("=" * 60)
    print("【数据清洗报告】")
    print("=" * 60)
    original_count = len(df)
    print(f"原始数据记录数：{original_count} 条")
    
    df_clean = df.copy()
    
    df_clean['学习日期'] = pd.to_datetime(df_clean['学习日期'], errors='coerce')
    invalid_date_count = df_clean['学习日期'].isna().sum()
    print(f"\n1. 日期格式处理：")
    print(f"   - 无效日期格式记录：{invalid_date_count} 条")
    df_clean = df_clean.dropna(subset=['学习日期'])
    
    missing_duration = df_clean['学习时长'].isna().sum()
    print(f"\n2. 缺失值处理：")
    print(f"   - 学习时长缺失记录：{missing_duration} 条")
    df_clean = df_clean.dropna(subset=['学习时长'])
    
    zero_duration = (df_clean['学习时长'] == 0).sum()
    over_limit = (df_clean['学习时长'] > 1440).sum()
    print(f"\n3. 异常学习时长处理：")
    print(f"   - 学习时长=0分钟记录：{zero_duration} 条")
    print(f"   - 学习时长>1440分钟记录：{over_limit} 条")
    df_clean = df_clean[(df_clean['学习时长'] > 0) & (df_clean['学习时长'] <= 1440)]
    
    duplicate_count = df_clean.duplicated().sum()
    print(f"\n4. 重复记录处理：")
    print(f"   - 重复记录数：{duplicate_count} 条")
    df_clean = df_clean.drop_duplicates()
    
    final_count = len(df_clean)
    removed_count = original_count - final_count
    print(f"\n【清洗结果汇总】")
    print(f"   - 清洗后有效记录数：{final_count} 条")
    print(f"   - 共删除无效记录：{removed_count} 条")
    print(f"   - 数据保留率：{final_count/original_count*100:.2f}%")
    
    return df_clean


def weekly_statistics(df):
    """
    周维度统计
    计算：每周总学习时长、每周有效学习人次、每周平均学习时长
    """
    df['周'] = df['学习日期'].dt.isocalendar().week
    df['年份'] = df['学习日期'].dt.year
    df['年周'] = df['年份'].astype(str) + '-W' + df['周'].astype(str).str.zfill(2)
    
    weekly_stats = df.groupby('年周').agg(
        每周总学习时长=('学习时长', 'sum'),
        每周有效学习人次=('学员ID', 'count'),
        每周平均学习时长=('学习时长', 'mean')
    ).round(2).reset_index()
    
    return weekly_stats


def daily_statistics(df):
    """
    日维度统计
    计算：每日总学习时长、每日有效学习人次
    """
    daily_stats = df.groupby('学习日期').agg(
        每日总学习时长=('学习时长', 'sum'),
        每日有效学习人次=('学员ID', 'count')
    ).reset_index()
    
    daily_stats = daily_stats.sort_values('学习日期')
    
    return daily_stats


def plot_daily_trend(daily_stats):
    """
    绘制每日学习时长趋势折线图
    标注峰值和谷值
    """
    fig, ax = plt.subplots(figsize=(14, 6))
    
    ax.plot(daily_stats['学习日期'], daily_stats['每日总学习时长'], 
            color='#2E86AB', linewidth=1.5, marker='o', markersize=3, 
            markerfacecolor='white', markeredgecolor='#2E86AB')
    
    ax.fill_between(daily_stats['学习日期'], daily_stats['每日总学习时长'], 
                    alpha=0.3, color='#2E86AB')
    
    max_idx = daily_stats['每日总学习时长'].idxmax()
    max_date = daily_stats.loc[max_idx, '学习日期']
    max_value = daily_stats.loc[max_idx, '每日总学习时长']
    
    min_idx = daily_stats['每日总学习时长'].idxmin()
    min_date = daily_stats.loc[min_idx, '学习日期']
    min_value = daily_stats.loc[min_idx, '每日总学习时长']
    
    ax.annotate(f'峰值: {int(max_value)}分钟\n{max_date.strftime("%Y-%m-%d")}',
                xy=(max_date, max_value),
                xytext=(max_date, max_value + 500),
                fontsize=10, color='#E74C3C',
                arrowprops=dict(arrowstyle='->', color='#E74C3C', lw=1.5),
                ha='center', fontweight='bold')
    
    ax.annotate(f'谷值: {int(min_value)}分钟\n{min_date.strftime("%Y-%m-%d")}',
                xy=(min_date, min_value),
                xytext=(min_date, min_value - 500),
                fontsize=10, color='#27AE60',
                arrowprops=dict(arrowstyle='->', color='#27AE60', lw=1.5),
                ha='center', fontweight='bold')
    
    ax.set_xlabel('学习日期', fontsize=12, fontweight='bold')
    ax.set_ylabel('每日总学习时长（分钟）', fontsize=12, fontweight='bold')
    ax.set_title('在线教育平台每日学习时长变化趋势', fontsize=14, fontweight='bold', pad=15)
    
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
    plt.xticks(rotation=45, ha='right')
    
    ax.grid(True, linestyle='--', alpha=0.7)
    ax.set_xlim(daily_stats['学习日期'].min(), daily_stats['学习日期'].max())
    
    mean_value = daily_stats['每日总学习时长'].mean()
    ax.axhline(y=mean_value, color='#F39C12', linestyle='--', linewidth=1.5, 
               label=f'平均值: {mean_value:.0f}分钟')
    ax.legend(loc='upper right', fontsize=10)
    
    plt.tight_layout()
    plt.savefig('daily_learning_trend.png', dpi=300, bbox_inches='tight', 
                facecolor='white', edgecolor='none')
    plt.show()
    
    return max_date, max_value, min_date, min_value, mean_value


def plot_completion_pie(df):
    """
    绘制课程完成率饼图
    """
    completion_counts = df['完成状态'].value_counts()
    
    fig, ax = plt.subplots(figsize=(8, 8))
    
    colors = ['#3498DB', '#E74C3C']
    explode = (0.05, 0)
    
    wedges, texts, autotexts = ax.pie(
        completion_counts.values,
        labels=completion_counts.index,
        autopct='%1.1f%%',
        colors=colors,
        explode=explode,
        shadow=True,
        startangle=90,
        textprops={'fontsize': 12, 'fontweight': 'bold'}
    )
    
    for autotext in autotexts:
        autotext.set_color('white')
        autotext.set_fontsize(14)
        autotext.set_fontweight('bold')
    
    ax.set_title('课程完成率分布', fontsize=14, fontweight='bold', pad=20)
    
    legend_labels = [f'{label}: {count}人次' for label, count in 
                     zip(completion_counts.index, completion_counts.values)]
    ax.legend(wedges, legend_labels, title="完成状态", loc="lower right",
              fontsize=10, title_fontsize=11)
    
    plt.tight_layout()
    plt.savefig('completion_rate_pie.png', dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.show()
    
    return completion_counts


def analyze_daily_trend(daily_stats, max_date, max_value, min_date, min_value, mean_value):
    """
    每日学习时长趋势业务分析
    """
    print("\n" + "=" * 60)
    print("【每日学习时长趋势分析报告】")
    print("=" * 60)
    
    daily_stats['星期'] = daily_stats['学习日期'].dt.dayofweek
    weekday_avg = daily_stats.groupby('星期')['每日总学习时长'].mean()
    weekday_names = ['周一', '周二', '周三', '周四', '周五', '周六', '周日']
    
    print("\n一、整体趋势特征：")
    print(f"   - 统计周期：{daily_stats['学习日期'].min().strftime('%Y-%m-%d')} 至 {daily_stats['学习日期'].max().strftime('%Y-%m-%d')}")
    print(f"   - 日均学习时长：{mean_value:.2f} 分钟（约 {mean_value/60:.1f} 小时）")
    print(f"   - 峰值日期：{max_date.strftime('%Y-%m-%d')}（{weekday_names[max_date.weekday()]}），学习时长 {int(max_value)} 分钟")
    print(f"   - 谷值日期：{min_date.strftime('%Y-%m-%d')}（{weekday_names[min_date.weekday()]}），学习时长 {int(min_value)} 分钟")
    print(f"   - 峰谷差值：{int(max_value - min_value)} 分钟，波动幅度 {(max_value-min_value)/mean_value*100:.1f}%")
    
    print("\n二、星期分布规律：")
    for i, (day_name, avg_value) in enumerate(zip(weekday_names, weekday_avg)):
        indicator = "↑" if avg_value > mean_value else "↓"
        print(f"   - {day_name}：平均 {avg_value:.0f} 分钟 {indicator}")
    
    best_day = weekday_names[weekday_avg.idxmax()]
    worst_day = weekday_names[weekday_avg.idxmin()]
    print(f"   - 学习高峰日：{best_day}")
    print(f"   - 学习低谷日：{worst_day}")
    
    print("\n三、学员行为规律解读：")
    print("   1. 学习习惯：学员学习行为呈现明显的周期性波动，反映工作日与休息日的差异")
    print("   2. 时间偏好：周末/特定时段学习活跃度更高，学员倾向于利用整块时间学习")
    print("   3. 学习节奏：峰谷波动显示学员并非每日坚持学习，存在间歇性学习特征")
    
    print("\n四、平台运营特征：")
    print("   1. 用户粘性：日均学习时长反映用户对平台内容的认可度和使用习惯")
    print("   2. 运营机会：谷值日期可作为推送提醒、活动运营的重点时机")
    print("   3. 资源配置：峰值时段需保障服务器稳定，优化用户体验")


def analyze_pie_chart(completion_counts):
    """
    饼图优缺点分析
    """
    total = completion_counts.sum()
    completed = completion_counts.get('已完成', 0)
    uncompleted = completion_counts.get('未完成', 0)
    completion_rate = completed / total * 100
    
    print("\n" + "=" * 60)
    print("【课程完成率饼图分析】")
    print("=" * 60)
    
    print(f"\n一、数据概览：")
    print(f"   - 已完成课程：{completed} 人次，占比 {completion_rate:.1f}%")
    print(f"   - 未完成课程：{uncompleted} 人次，占比 {100-completion_rate:.1f}%")
    print(f"   - 总学习人次：{total} 人次")
    
    print(f"\n二、饼图展示课程完成率的优点：")
    print("   1. 直观易懂：饼图以圆形面积展示占比，非专业人士也能快速理解")
    print("   2. 占比清晰：各部分占整体的比例一目了然，适合展示构成关系")
    print("   3. 视觉冲击：色彩对比鲜明，能快速吸引注意力，适合汇报展示")
    print("   4. 简洁明了：对于2-5个类别的数据展示效果最佳，避免信息过载")
    print("   5. 易于比较：通过扇形面积大小可直观比较各类别的相对大小")
    
    print(f"\n三、饼图展示课程完成率的缺点：")
    print("   1. 缺乏趋势对比：无法展示时间维度的变化趋势，只能呈现静态快照")
    print("   2. 无法展示细分维度：不能同时展示不同课程、不同学员群体的完成率差异")
    print("   3. 面积感知偏差：人眼对面积差异的感知不如长度差异敏感，精确比较困难")
    print("   4. 类别限制：当类别过多时，饼图会显得杂乱，可读性下降")
    print("   5. 缺乏绝对数值：仅展示比例，难以获取具体数值信息（需配合标签）")
    print("   6. 无法展示关联：无法呈现完成率与其他变量（如学习时长）的关系")


def provide_recommendations(df, weekly_stats, daily_stats):
    """
    基于统计分析结果提供优化建议
    """
    print("\n" + "=" * 60)
    print("【在线教育学习行为优化建议】")
    print("=" * 60)
    
    avg_duration = df['学习时长'].mean()
    completion_rate = (df['完成状态'] == '已完成').sum() / len(df) * 100
    
    daily_stats['星期'] = daily_stats['学习日期'].dt.dayofweek
    weekday_avg = daily_stats.groupby('星期')['每日总学习时长'].mean()
    low_days = weekday_avg.nsmallest(2).index.tolist()
    weekday_names = ['周一', '周二', '周三', '周四', '周五', '周六', '周日']
    
    print(f"\n一、学习时长优化建议：")
    print(f"   当前平均学习时长：{avg_duration:.1f} 分钟/次")
    if avg_duration < 45:
        print("   建议：")
        print("   - 优化课程内容设计，增加短视频、微课等形式，适应碎片化学习")
        print("   - 设置学习里程碑和奖励机制，激励学员延长学习时间")
        print("   - 推送个性化学习提醒，培养每日学习习惯")
    else:
        print("   建议：")
        print("   - 保持现有课程节奏，可适当增加深度内容")
        print("   - 设置休息提醒，避免学习疲劳影响效果")
    
    print(f"\n二、课程完成率优化建议：")
    print(f"   当前完成率：{completion_rate:.1f}%")
    if completion_rate < 70:
        print("   建议：")
        print("   - 分析未完成学员的学习路径，识别流失节点")
        print("   - 设置阶段性学习目标，降低课程完成的心理门槛")
        print("   - 增加互动元素（测验、讨论），提升学习参与度")
        print("   - 对长时间未学习学员进行召回提醒")
    else:
        print("   建议：")
        print("   - 总结高完成率课程的特征，推广成功经验")
        print("   - 开发进阶课程，满足已完成学员的持续学习需求")
    
    print(f"\n三、学习时间分布优化建议：")
    print(f"   学习低谷日：{', '.join([weekday_names[d] for d in low_days])}")
    print("   建议：")
    print("   - 在低谷日推送学习提醒和精选内容，激活学习意愿")
    print("   - 设置「学习打卡」活动，培养固定学习习惯")
    print("   - 高峰日保障服务稳定性，优化用户体验")
    
    print(f"\n四、平台运营综合建议：")
    print("   1. 数据驱动运营：建立学习行为监测仪表盘，实时跟踪关键指标")
    print("   2. 个性化推荐：基于学习历史推荐适合的课程和内容")
    print("   3. 社区建设：建立学习社群，促进学员间的互动和激励")
    print("   4. 激励体系：设计积分、徽章、证书等激励机制")
    print("   5. 内容迭代：根据学习数据反馈持续优化课程内容和结构")


def main():
    """
    主函数：执行完整的数据分析流程
    """
    print("\n" + "=" * 60)
    print("在线教育学习行为数据分析系统")
    print("=" * 60)
    
    print("\n【步骤1】生成示例数据集...")
    df = generate_sample_data()
    print(f"原始数据集已生成，共 {len(df)} 条记录")
    
    print("\n【步骤2】执行数据清洗...")
    df_clean = clean_data(df)
    
    print("\n【步骤3】执行周维度统计...")
    weekly_stats = weekly_statistics(df_clean)
    print("\n每周学习统计表：")
    print(weekly_stats.to_string(index=False))
    
    print("\n【步骤4】执行日维度统计...")
    daily_stats = daily_statistics(df_clean)
    print(f"日维度统计完成，共 {len(daily_stats)} 天数据")
    
    print("\n【步骤5】绘制每日学习时长趋势图...")
    max_date, max_value, min_date, min_value, mean_value = plot_daily_trend(daily_stats)
    
    print("\n【步骤6】绘制课程完成率饼图...")
    completion_counts = plot_completion_pie(df_clean)
    
    analyze_daily_trend(daily_stats, max_date, max_value, min_date, min_value, mean_value)
    
    analyze_pie_chart(completion_counts)
    
    provide_recommendations(df_clean, weekly_stats, daily_stats)
    
    print("\n" + "=" * 60)
    print("分析完成！图表已保存为：")
    print("  - daily_learning_trend.png（每日学习时长趋势图）")
    print("  - completion_rate_pie.png（课程完成率饼图）")
    print("=" * 60)
    
    return df_clean, weekly_stats, daily_stats


if __name__ == "__main__":
    df_clean, weekly_stats, daily_stats = main()
