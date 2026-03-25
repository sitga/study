"""
在线教育学习行为数据分析系统
功能：数据清洗、统计计算、可视化展示、业务分析
技术栈：Python + Pandas + Matplotlib
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# ============================================
# 第一部分：生成模拟数据（实际使用时替换为真实数据文件）
# ============================================
def generate_sample_data(n_records=5000, start_date='2024-01-01', end_date='2024-03-31'):
    """
    生成模拟的在线教育学习行为数据集
    包含字段：学员ID、课程ID、学习时长、完成状态、学习日期
    """
    np.random.seed(42)
    
    # 生成日期范围
    date_range = pd.date_range(start=start_date, end=end_date, freq='D')
    
    data = []
    for i in range(n_records):
        # 学员ID：1000-1099
        student_id = np.random.randint(1000, 1100)
        
        # 课程ID：C001-C050
        course_id = f"C{np.random.randint(1, 51):03d}"
        
        # 学习时长：0-180分钟为主，包含一些异常值
        if np.random.random() < 0.05:  # 5%异常值
            study_duration = np.random.choice([0, np.random.randint(1441, 2000)])
        else:
            study_duration = np.random.exponential(30) + np.random.randint(5, 60)
            study_duration = min(study_duration, 180)
        
        # 完成状态
        completion_status = np.random.choice(['已完成', '未完成'], p=[0.35, 0.65])
        
        # 学习日期
        study_date = np.random.choice(date_range)
        
        # 随机制造一些缺失值和错误格式（约2%）
        if np.random.random() < 0.02:
            study_duration = np.nan
        if np.random.random() < 0.01:
            study_date = None
        
        data.append({
            '学员ID': student_id,
            '课程ID': course_id,
            '学习时长': study_duration,
            '完成状态': completion_status,
            '学习日期': study_date
        })
    
    df = pd.DataFrame(data)
    
    # 制造一些重复记录
    duplicates = df.sample(n=50, random_state=42)
    df = pd.concat([df, duplicates], ignore_index=True)
    
    return df


# ============================================
# 第二部分：数据清洗
# ============================================
def clean_data(df):
    """
    数据清洗函数
    1. 处理缺失值
    2. 处理日期格式错误
    3. 过滤异常学习时长（=0或>1440分钟）
    4. 去除重复记录
    """
    print("=" * 60)
    print("【数据清洗报告】")
    print("=" * 60)
    
    original_count = len(df)
    print(f"原始数据记录数：{original_count}")
    
    # 1. 删除缺失值
    df_clean = df.dropna(subset=['学员ID', '课程ID', '学习时长', '学习日期'])
    after_missing = len(df_clean)
    print(f"删除缺失值后：{after_missing} 条（删除 {original_count - after_missing} 条）")
    
    # 2. 确保学习时长为数值型
    df_clean['学习时长'] = pd.to_numeric(df_clean['学习时长'], errors='coerce')
    df_clean = df_clean.dropna(subset=['学习时长'])
    
    # 3. 确保日期格式正确
    df_clean['学习日期'] = pd.to_datetime(df_clean['学习日期'], errors='coerce')
    df_clean = df_clean.dropna(subset=['学习日期'])
    after_date = len(df_clean)
    print(f"日期格式清洗后：{after_date} 条（删除 {after_missing - after_date} 条）")
    
    # 4. 过滤异常学习时长：=0 或 >1440分钟（24小时）
    before_filter = len(df_clean)
    df_clean = df_clean[(df_clean['学习时长'] > 0) & (df_clean['学习时长'] <= 1440)]
    after_filter = len(df_clean)
    print(f"过滤异常时长后：{after_filter} 条（删除 {before_filter - after_filter} 条，时长=0或>1440分钟）")
    
    # 5. 去除重复记录
    before_dup = len(df_clean)
    df_clean = df_clean.drop_duplicates()
    after_dup = len(df_clean)
    print(f"去除重复记录后：{after_dup} 条（删除 {before_dup - after_dup} 条重复）")
    
    # 6. 添加周信息
    df_clean['学习日期'] = pd.to_datetime(df_clean['学习日期'])
    df_clean['周'] = df_clean['学习日期'].dt.isocalendar().week
    df_clean['年'] = df_clean['学习日期'].dt.isocalendar().year
    df_clean['年周'] = df_clean['年'].astype(str) + '-W' + df_clean['周'].astype(str).str.zfill(2)
    
    print("-" * 60)
    print(f"清洗后有效数据：{after_dup} 条")
    print(f"数据有效率：{after_dup/original_count*100:.2f}%")
    print("=" * 60)
    
    return df_clean


# ============================================
# 第三部分：周维度统计
# ============================================
def weekly_statistics(df):
    """
    周维度统计
    计算：每周总学习时长、每周有效学习人次、每周平均学习时长
    """
    print("\n" + "=" * 60)
    print("【周维度统计】")
    print("=" * 60)
    
    weekly_stats = df.groupby('年周').agg({
        '学习时长': ['sum', 'mean', 'count'],
        '学员ID': 'nunique'
    }).round(2)
    
    weekly_stats.columns = ['每周总学习时长(分钟)', '每周平均学习时长(分钟)', '每周学习记录数', '每周有效学习人次']
    weekly_stats = weekly_stats.reset_index()
    
    # 重新计算平均学习时长 = 总时长 / 人次
    weekly_stats['每周平均学习时长(分钟)'] = (weekly_stats['每周总学习时长(分钟)'] / weekly_stats['每周有效学习人次']).round(2)
    
    # 选择需要的列
    weekly_stats = weekly_stats[['年周', '每周总学习时长(分钟)', '每周有效学习人次', '每周平均学习时长(分钟)']]
    
    print(weekly_stats.to_string(index=False))
    print("=" * 60)
    
    return weekly_stats


# ============================================
# 第四部分：日维度统计
# ============================================
def daily_statistics(df):
    """
    日维度统计
    计算：每日总学习时长、每日有效学习人次
    """
    print("\n" + "=" * 60)
    print("【日维度统计（前10天示例）】")
    print("=" * 60)
    
    daily_stats = df.groupby('学习日期').agg({
        '学习时长': 'sum',
        '学员ID': 'nunique'
    }).round(2)
    
    daily_stats.columns = ['每日总学习时长(分钟)', '每日有效学习人次']
    daily_stats = daily_stats.reset_index()
    
    print(daily_stats.head(10).to_string(index=False))
    print(f"\n... 共 {len(daily_stats)} 天的数据")
    print("=" * 60)
    
    return daily_stats


# ============================================
# 第五部分：可视化 - 每日学习时长趋势折线图
# ============================================
def plot_daily_trend(daily_stats, save_path='daily_trend.png'):
    """
    绘制每日学习时长趋势折线图
    标注峰值、谷值
    """
    fig, ax = plt.subplots(figsize=(14, 6))
    
    dates = daily_stats['学习日期']
    durations = daily_stats['每日总学习时长(分钟)']
    
    # 绘制折线
    ax.plot(dates, durations, color='#2E86AB', linewidth=2, marker='o', markersize=3, alpha=0.8)
    
    # 标注峰值
    max_idx = durations.idxmax()
    max_date = dates.iloc[max_idx]
    max_value = durations.iloc[max_idx]
    ax.annotate(f'峰值\n{max_value:.0f}分钟\n{max_date.strftime("%m-%d")}',
                xy=(max_date, max_value),
                xytext=(max_date, max_value + max_value*0.1),
                ha='center',
                fontsize=10,
                color='#E94F37',
                fontweight='bold',
                arrowprops=dict(arrowstyle='->', color='#E94F37'))
    
    # 标注谷值
    min_idx = durations.idxmin()
    min_date = dates.iloc[min_idx]
    min_value = durations.iloc[min_idx]
    ax.annotate(f'谷值\n{min_value:.0f}分钟\n{min_date.strftime("%m-%d")}',
                xy=(min_date, min_value),
                xytext=(min_date, min_value - max_value*0.15),
                ha='center',
                fontsize=10,
                color='#6A994E',
                fontweight='bold',
                arrowprops=dict(arrowstyle='->', color='#6A994E'))
    
    # 设置标题和标签
    ax.set_title('每日学习时长变化趋势', fontsize=16, fontweight='bold', pad=20)
    ax.set_xlabel('学习日期', fontsize=12)
    ax.set_ylabel('每日总学习时长（分钟）', fontsize=12)
    
    # 设置网格
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.set_axisbelow(True)
    
    # 格式化x轴日期
    ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter('%m-%d'))
    plt.xticks(rotation=45)
    
    # 添加平均值参考线
    mean_value = durations.mean()
    ax.axhline(y=mean_value, color='#F18F01', linestyle='--', linewidth=1.5, alpha=0.7, label=f'平均值: {mean_value:.0f}分钟')
    ax.legend(loc='upper right')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n【图表已保存】每日学习时长趋势图：{save_path}")
    plt.show()
    
    return fig


# ============================================
# 第六部分：可视化 - 课程完成率饼图
# ============================================
def plot_completion_pie(df, save_path='completion_rate.png'):
    """
    绘制课程完成率饼图
    """
    completion_counts = df['完成状态'].value_counts()
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    colors = ['#52B788', '#E63946']  # 绿色：已完成，红色：未完成
    explode = (0.05, 0)  # 突出显示已完成
    
    wedges, texts, autotexts = ax.pie(
        completion_counts.values,
        labels=completion_counts.index,
        autopct='%1.2f%%',
        startangle=90,
        colors=colors,
        explode=explode,
        shadow=True,
        textprops={'fontsize': 12}
    )
    
    # 设置百分比文字样式
    for autotext in autotexts:
        autotext.set_fontsize(14)
        autotext.set_fontweight('bold')
        autotext.set_color('white')
    
    # 添加数量标注
    total = completion_counts.sum()
    for i, (label, count) in enumerate(completion_counts.items()):
        percentage = count / total * 100
        print(f"  {label}: {count} 条记录 ({percentage:.2f}%)")
    
    ax.set_title('课程完成率分布', fontsize=16, fontweight='bold', pad=20)
    
    # 添加图例
    ax.legend(wedges, [f'{label}: {count}条' for label, count in completion_counts.items()],
              title="完成状态",
              loc="center left",
              bbox_to_anchor=(1, 0, 0.5, 1))
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n【图表已保存】课程完成率饼图：{save_path}")
    plt.show()
    
    return fig, completion_counts


def analyze_pie_chart_pros_cons():
    """
    分析饼图展示课程完成率的优点与缺点
    """
    analysis = """
╔══════════════════════════════════════════════════════════════════════════════╗
║                    饼图展示课程完成率的优缺点分析                              ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  【优点】                                                                     ║
║  1. 直观易懂：饼图以圆形分割的方式展示占比关系，观众一眼就能看出各部分         ║
║     与整体的比例关系，无需复杂的数学计算。                                     ║
║  2. 占比清晰：特别适合展示"已完成"与"未完成"这种二元或少量分类的占比           ║
║     情况，比例差异一目了然。                                                  ║
║  3. 视觉冲击力强：色彩区分明显，在汇报演示中能够快速抓住观众注意力。           ║
║  4. 强调整体性：强调各部分构成一个完整的整体（100%），适合展示完成率          ║
║     这一整体性指标。                                                          ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  【缺点】                                                                     ║
║  1. 无法展示细分维度：饼图只能展示总体完成率，无法同时展示不同课程、           ║
║     不同学员群体、不同时间段的完成率差异。                                    ║
║  2. 缺乏趋势对比：饼图是静态的，无法展示完成率随时间的变化趋势，              ║
║     不利于分析改进效果。                                                      ║
║  3. 分类过多时效果差：如果完成状态细分过多（如"已完成""进行中""未开始"        ║
║     "已放弃"等），饼图会变得拥挤难以辨认。                                    ║
║  4. 精确比较困难：当两部分占比接近时（如45% vs 55%），人眼难以准确            ║
║     判断差异大小。                                                            ║
║  5. 数据量信息缺失：饼图只展示比例，不展示实际的样本数量，可能误导           ║
║     判断（如100人中的65% vs 10000人中的65%看起来一样）。                      ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  【改进建议】                                                                 ║
║  • 结合柱状图展示不同课程的完成率对比                                         ║
║  • 结合折线图展示完成率的时间趋势                                             ║
║  • 在饼图上标注具体数值和样本量                                               ║
║  • 使用堆叠柱状图替代多分类占比展示                                           ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""
    print(analysis)


# ============================================
# 第七部分：业务分析解读
# ============================================
def business_analysis(daily_stats, weekly_stats, completion_counts):
    """
    业务分析解读与优化建议
    """
    analysis = f"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                         在线教育学习行为业务分析解读                           ║
╠══════════════════════════════════════════════════════════════════════════════╣

【一、每日学习时长趋势分析】

1. 趋势特征：
   • 从折线图可以观察到学员学习行为呈现明显的周期性波动规律
   • 峰值出现在 {daily_stats.loc[daily_stats['每日总学习时长(分钟)'].idxmax(), '学习日期'].strftime('%Y年%m月%d日')}，
     当日总学习时长达到 {daily_stats['每日总学习时长(分钟)'].max():.0f} 分钟
   • 谷值出现在 {daily_stats.loc[daily_stats['每日总学习时长(分钟)'].idxmin(), '学习日期'].strftime('%Y年%m月%d日')}，
     当日总学习时长为 {daily_stats['每日总学习时长(分钟)'].min():.0f} 分钟
   • 日均学习时长约为 {daily_stats['每日总学习时长(分钟)'].mean():.0f} 分钟

2. 反映的学员学习行为规律：
   • 工作日与周末差异：通常工作日学习时间较为分散，周末可能出现学习高峰
   • 学习习惯养成：部分学员形成了固定的学习节奏，表现为周期性的波动
   • 课程周期影响：若存在课程截止日期，可能在截止日期前出现学习高峰

3. 平台运营特征：
   • 用户活跃度存在波动，需要持续的内容更新和运营活动来维持活跃度
   • 峰值日期可能与平台推广活动、新课程上线等运营事件相关

【二、课程完成率分析】

1. 当前完成率状况：
   • 已完成：{completion_counts.get('已完成', 0)} 条记录 ({completion_counts.get('已完成', 0)/completion_counts.sum()*100:.2f}%)
   • 未完成：{completion_counts.get('未完成', 0)} 条记录 ({completion_counts.get('未完成', 0)/completion_counts.sum()*100:.2f}%)
   • 整体完成率约为 {completion_counts.get('已完成', 0)/completion_counts.sum()*100:.2f}%

2. 业务洞察：
   • 完成率偏低可能反映课程难度、内容吸引力或学员时间投入不足等问题
   • 需要深入分析未完成学员的流失节点，找出关键流失原因

【三、优化建议】

1. 提升课程完成率：
   ✓ 优化课程结构设计，设置合理的学习路径和阶段性目标
   ✓ 增加互动元素（测验、讨论、作业）提高学员参与度
   ✓ 建立学习提醒机制，在学员长时间未学习时主动触达
   ✓ 提供学习进度可视化，让学员清晰感知完成情况

2. 优化学习体验：
   ✓ 根据每日学习时长趋势，在低谷期推出激励活动
   ✓ 分析高峰期的学习内容类型，复制成功经验到其他课程
   ✓ 提供移动端学习支持，满足碎片化学习需求

3. 数据驱动运营：
   ✓ 建立学员分层体系，针对不同活跃度学员采取差异化运营策略
   ✓ 监控关键转化节点，及时发现并解决流失问题
   ✓ 定期进行A/B测试，验证优化措施效果

4. 内容策略优化：
   ✓ 控制单节课程时长，建议15-20分钟为宜
   ✓ 增加实战案例和实践环节，提升学习实用性
   ✓ 建立课程评价体系，持续优化低评分课程

╚══════════════════════════════════════════════════════════════════════════════╝
"""
    print(analysis)


# ============================================
# 主程序入口
# ============================================
def main():
    """
    主程序：执行完整的在线教育学习行为数据分析流程
    """
    print("\n" + "="*70)
    print("         在线教育学习行为数据分析系统")
    print("="*70)
    
    # 1. 生成/加载数据
    print("\n【步骤1】生成模拟数据集...")
    df = generate_sample_data(n_records=5000)
    print(f"已生成 {len(df)} 条模拟数据")
    print("\n数据预览（前5行）：")
    print(df.head().to_string())
    
    # 2. 数据清洗
    print("\n")
    df_clean = clean_data(df)
    
    # 3. 周维度统计
    weekly_stats = weekly_statistics(df_clean)
    
    # 4. 日维度统计
    daily_stats = daily_statistics(df_clean)
    
    # 5. 可视化 - 每日趋势
    print("\n【步骤5】生成每日学习时长趋势图...")
    plot_daily_trend(daily_stats)
    
    # 6. 可视化 - 完成率饼图
    print("\n【步骤6】生成课程完成率饼图...")
    _, completion_counts = plot_completion_pie(df_clean)
    
    # 7. 饼图优缺点分析
    print("\n【步骤7】饼图优缺点分析")
    analyze_pie_chart_pros_cons()
    
    # 8. 业务分析
    print("\n【步骤8】业务分析解读")
    business_analysis(daily_stats, weekly_stats, completion_counts)
    
    # 9. 保存清洗后的数据
    output_file = 'cleaned_data.csv'
    df_clean.to_csv(output_file, index=False, encoding='utf-8-sig')
    print(f"\n【数据导出】清洗后的数据已保存至：{output_file}")
    
    # 10. 保存统计表格
    weekly_stats.to_csv('weekly_statistics.csv', index=False, encoding='utf-8-sig')
    daily_stats.to_csv('daily_statistics.csv', index=False, encoding='utf-8-sig')
    print(f"【数据导出】周统计表：weekly_statistics.csv")
    print(f"【数据导出】日统计表：daily_statistics.csv")
    
    print("\n" + "="*70)
    print("                    分析完成！")
    print("="*70)
    
    return df_clean, weekly_stats, daily_stats


if __name__ == "__main__":
    main()
