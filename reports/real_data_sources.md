# 真实病例数据源核验

核验日期 2026-12-01。首轮核验发布元数据、论文与许可。随后已完成 TCM-SD 作者版入库，状态见文末。

## 首选主数据集 TCM-SD

Ren 等在 CCL 2022 报告归一化后的基准包括 54,152 条真实中文临床记录、148 类证候。论文描述病史、主诉、四诊合并记录、疾病名称/编码和证候名，作者声明原数据已脱敏。作者仓库明确标注数据许可为 CC BY-NC-SA 4.0，仓库代码页显示 MIT。论文、数据、代码和 ZY-BERT 权重是独立资产。仓库索引列出 `TCM_SD_train_dev.zip`、`test.json`、`test_no_answer.json` 和样本包，天池 139034 是作者 README 给出的发布入口。规模为论文报告值，当前未验证下载版本的文件内计数与哈希。 [论文出版页](https://aclanthology.org/2022.ccl-1.80/) [论文全文第 4 节与致谢](https://arxiv.org/html/2203.10839v2) [作者发布与数据许可](https://github.com/Borororo/ZY-BERT#dataset-info) [天池数据页](https://tianchi.aliyun.com/dataset/139034)

建议使用原作者训练/开发数据进行 Train、Validation 和独立 Calibration，完整保留官方 Test。拿到许可范围内的发布文件后，在本地核验文件 SHA-256、样本数、标签定义、患者分组字段与重复情况。论文描述的四诊记录是合并模板，真实字段缺失分析需要经专家确认可解析字段，分别记录未采集、模板默认填充、可解析阴性和解析失败。参考标签仅使用发布版本明确给出的单标签。禁止把参考证候、按金标签拼接的知识、最终诊断或推断时未获得的信息拼到特征文本。若无法做病例跨段分组与近重复排查，报告该限制并暂停需要患者级隔离的分析。

## 独立候选 TCMEval-SDT

Wang 等在 Scientific Data 发表数据描述。原文报告 300 条来自医院医案、公开文献与网络等来源的病例，经专家整理、匿名化与标注。数据为 CC BY 4.0，论文引用 Figshare v4。本次访问 Figshare DOI 返回 403，许可与版本由论文 Data Records 和数据引用核对，文件清单和哈希待核验。原分割是 Train 200、Validation 50、Test 50。作者指出后两份省略辨证推理题及正确选项相关内容。公开文件能否提供可映射的单一参考主证需要另查。适合考虑小规模外部复核。用于外部准确率或共形覆盖率前，先核验参考标签、跨源样本重叠、证候编码和预注册的适用范围。 [论文全文 Data Records](https://pmc.ncbi.nlm.nih.gov/articles/PMC11906624/) [Figshare v4](https://doi.org/10.6084/m9.figshare.27184596.v4)

## 受控备选 CCL25-Eval TCM-TBOSD

齐鲁工业大学与山东中医药大学附属医院等发布真实医案评测，辨证任务为多标签。官方仓库要求按流程提交数据使用与保密承诺书，使用限非营利科研。面向未来可靠多标签研究，当前无申请回执，不纳入闭集单参考主证实验。 [评测总结](https://aclanthology.org/anthology-files/pdf/ccl/2025.ccl-2.45.pdf) [官方申请说明](https://github.com/QLU-NLP/TCM-Syndrome-and-Disease-Differentiation-and-Prescription-Recommendation)

## 首轮来源核验时的阻塞

本段原为首轮入库前的状态。真实数据已入库，版本、哈希及划分见 data_audit.md。2026-12-04 用户要求删除项目自设的数据使用审批前置要求并开始本地试训。

## 后续入库记录

已在本地归档 TCM-SD 作者版训练/开发文件与无答案测试索引。上节的待入库状态由 [真实数据入库审计](data_audit.md) 中的核验结果更新。官方有答案的测试文件保持封存。
