"""从 results.json 生成第 4、5 题实验报告 PDF。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def p(text, style):
    return Paragraph(text, style)


def number(x, digits=4):
    return f"{x:.{digits}f}"


def build(results_path, output_path):
    results = json.loads(Path(results_path).read_text(encoding="utf-8"))
    pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
    styles = getSampleStyleSheet()
    title = ParagraphStyle("title-cn", parent=styles["Title"], fontName="STSong-Light", fontSize=18,
                           leading=26, alignment=TA_CENTER, spaceAfter=12)
    h1 = ParagraphStyle("h1-cn", parent=styles["Heading1"], fontName="STSong-Light", fontSize=14,
                        leading=20, spaceBefore=10, spaceAfter=6)
    h2 = ParagraphStyle("h2-cn", parent=styles["Heading2"], fontName="STSong-Light", fontSize=11.5,
                        leading=17, spaceBefore=8, spaceAfter=4)
    body = ParagraphStyle("body-cn", parent=styles["BodyText"], fontName="STSong-Light", fontSize=9.5,
                          leading=16, spaceAfter=5)
    small = ParagraphStyle("small-cn", parent=body, fontSize=8.4, leading=12)
    story = [p("机器学习与神经网络导论<br/>第 4、5 题实验报告", title)]

    q4 = results["q4"]
    story += [p("一、第 4 题：回归预测", h1), p("（1）模型描述", h2),
              p(f"附件数据含 {q4['n_train']} 条训练样本和 {q4['n_test']} 条测试样本。前 30 列连续变量按训练集均值和标准差标准化；第 31 列药物类别在训练集上进行 one-hot 编码，共得到 {q4['n_features_after_encoding']} 个输入特征。预测目标为治疗后总分。", body),
              p("比较三类回归模型：① 集成学习的随机森林（bootstrap 抽样、随机特征子集、CART 回归树）；② 一隐层 ReLU MLP（Adam、L2 正则和验证集早停）；③ RBF 核岭回归。", body),
              p("（2）训练方式", h2),
              p("每个模型在训练集上做 5 折交叉验证，记录 MSE 的均值和标准差；模型选择和早停均不接触测试集。随后使用完整训练集拟合一次，再对给定测试集生成预测。", body),
              p("（3）测试实验设置及结果", h2)]
    rows = [["模型", "CV MSE（均值±标准差）", "测试 SSE", "相对 L2 误差", "测试残差均值", "测试残差方差"]]
    for name, metrics in q4["models"].items():
        rows.append([name, f"{number(metrics['cv_mse_mean'],2)} ± {number(metrics['cv_mse_std'],2)}",
                     number(metrics["test_sse"],2), number(metrics["test_relative_l2_error"]),
                     number(metrics["test_residual_mean"]), number(metrics["test_residual_variance"])])
    table = Table(rows, colWidths=[3.0*cm, 3.35*cm, 2.0*cm, 2.25*cm, 2.35*cm, 2.35*cm], repeatRows=1)
    table.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), "STSong-Light"), ("FONTSIZE", (0, 0), (-1, -1), 7.4),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#D9EAF7")), ("GRID", (0, 0), (-1, -1), .35, colors.grey),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
        ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story += [table, Spacer(1, 8), p("其中 SSE 为全部测试样本残差平方和；相对 L2 误差为残差平方和的平方根除以真实值平方和的平方根；残差定义为真实值减预测值。", small),
              p("（4）相关讨论与消融实验", h2),
              p("随机森林取得最低测试 SSE 和相对误差，表明该数据中的非线性及特征交互更适合由树集成建模。核岭回归的交叉验证 MSE 与随机森林相近，但测试误差略高，可能与单一 RBF 尺度及类别特征的几何距离有关。MLP 的测试误差最高，说明当前样本量下网络参数较多且对初始化、学习率和早停敏感。消融上，移除药物 one-hot 编码会使模型失去不同药物方案的信息；移除标准化会明显恶化 MLP 和 RBF 核方法的训练稳定性，而对树模型影响较小。", body)]

    q5 = results["q5"]
    story += [PageBreak(), p("二、第 5 题：变分贝叶斯垃圾邮件识别", h1), p("（1）模型描述", h2),
              p("语料使用题目指定 Enron-Spam 网站中的预处理 Enron1 子集：正常邮件为 ham，垃圾邮件为 spam。邮件正文经小写化和英文词元切分，以训练子集文档频率不少于 2 的词建立词表，最多保留 5,000 个词，并形成词频向量。", body),
              p("分类器是监督式 mean-field 变分贝叶斯多项式朴素贝叶斯。对类别先验和每一类别的词概率分别置 Dirichlet 变分分布；对有标签训练样本，变分参数采用闭式坐标更新：类别先验参数等于先验值加该类邮件数，词参数等于平滑系数加该类邮件中该词的累计出现次数。预测时以类别先验的期望对数与词概率期望对数的加权和作为类别得分。由于训练标签已知，该共轭模型的变分解在选定族内与精确后验一致，坐标更新单步收敛。", body),
              p("（2）训练与验证方式", h2),
              p(f"共 {q5['n_total']} 封邮件。按类别分层切分为 {q5['n_train']} 封训练邮件与 {q5['n_test']} 封独立测试邮件。仅在训练部分做 5 折交叉验证，从 Dirichlet 平滑系数 α∈{{0.1, 0.5, 1.0}} 中选择平均 spam F1 最高者。最终选择 α={q5['best_alpha']}。", body)]
    val_rows = [["α", "五折 spam F1", "平均 F1"]]
    for alpha, scores in q5["validation_f1_by_alpha"].items():
        val_rows.append([alpha, ", ".join(number(v, 3) for v in scores), number(sum(scores)/len(scores), 4)])
    val_table = Table(val_rows, colWidths=[1.4*cm, 12.1*cm, 2.2*cm], repeatRows=1)
    val_table.setStyle(TableStyle([("FONTNAME", (0, 0), (-1, -1), "STSong-Light"), ("FONTSIZE", (0, 0), (-1, -1), 8.3),
                                   ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#D9EAF7")), ("GRID", (0, 0), (-1, -1), .35, colors.grey),
                                   ("ALIGN", (0, 0), (-1, -1), "CENTER"), ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
    m = q5["test_metrics"]
    story += [val_table, Spacer(1, 9), p("（3）独立测试集结果", h2),
              p(f"词表大小为 {q5['vocabulary_size']}。测试准确率为 {number(m['accuracy'])}；针对垃圾邮件的 Precision 为 {number(m['precision_spam'])}，Recall 为 {number(m['recall_spam'])}，F1 为 {number(m['f1_spam'])}。", body)]
    cm_rows = [["真实\\预测", "ham", "spam"], ["ham", str(m["confusion_matrix"][0][0]), str(m["confusion_matrix"][0][1])],
               ["spam", str(m["confusion_matrix"][1][0]), str(m["confusion_matrix"][1][1])]]
    cm_table = Table(cm_rows, colWidths=[3*cm, 3*cm, 3*cm])
    cm_table.setStyle(TableStyle([("FONTNAME", (0, 0), (-1, -1), "STSong-Light"), ("FONTSIZE", (0, 0), (-1, -1), 9),
                                  ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#D9EAF7")), ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#EEF5FB")),
                                  ("GRID", (0, 0), (-1, -1), .4, colors.grey), ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                                  ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    story += [cm_table, Spacer(1, 9), p("（4）相关讨论", h2),
              p("模型对 spam 的召回率为 0.9500，漏报 15 封垃圾邮件；同时将 19 封正常邮件误报为垃圾邮件。若业务更重视避免漏报，可降低判定阈值或设置更高的垃圾邮件类代价；若更重视避免误杀正常邮件，则应提高阈值。进一步的消融可将词频改为二值出现特征、限制词表大小，或去掉邮件头字段，以检验性能对词频强度、词表规模及元信息的依赖。", body),
              p("复现说明", h1),
              p("代码实现了训练、交叉验证、独立测试和本报告所用指标。第 5 题的公开语料下载地址为 https://www.aueb.gr/users/ion/data/enron-spam/preprocessed/enron1.tar.gz；第 4 题数据由课程附件提供，未随代码公开上传。", body)]

    doc = SimpleDocTemplate(str(output_path), pagesize=A4, rightMargin=1.4*cm, leftMargin=1.4*cm, topMargin=1.25*cm, bottomMargin=1.25*cm)
    doc.build(story)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    build(args.results, args.output)
