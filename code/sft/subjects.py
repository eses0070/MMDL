"""Conservative question-level subject assignment for sources with broad labels."""
import re

QUOTAS = {
    "math": 150, "physics": 120, "chemistry": 100, "biology": 110,
    "electrical": 100, "mechanical": 80, "computer_science": 80, "engineering": 90,
    "economics": 90, "accounting": 80, "finance": 80, "management": 70,
    "anatomy": 90, "clinical": 90, "pharmacy_health": 60,
    "history": 80, "geography": 80, "psychology": 70, "social_education": 80,
    "fine_art": 80, "design": 70, "music": 50,
    "recognition": 100, "spatial": 100, "ocr_document": 100, "charts_visual": 100,
}

# Expressions are deliberately subject-specific so a mention of "cell" or
# "force", for instance, does not override the source's domain.
KEYWORDS = {
    "math": r"pythagor|quadratic|polynomial|trigonometr|parabola|isosceles|equilateral|fraction of|derivative of|integral of|抛物线|三角函数|正方形|因式分解|函数的|方程组|半径|圆的|平行四边形|全等|直角三角形",
    "physics": r"momentum|kinetic energy|wave(length|form)|lorentz|gravitational|photon|diffraction|refraction|acceleration|projectile|newton.s law|oscillation|机械能|速度|加速度|洛伦兹|磁感应|波长|物理|光线|折射|电场|滑动摩擦|向心力|弹簧|滑轮",
    "chemistry": r"molar|molecule|molecular|periodic table|electronegativity|oxidation|reagent|electrolysis|titration|hydrocarbon|chemical reaction|ionic bond|crystal structure|化学|摩尔|分子式|氧化还原|溶液|盐酸|硫酸|离子方程|滴定|电解|反应物|物质的量",
    "biology": r"chromosom|photosynth|ecosystem|offspring|genotype|phenotype|mitosis|meiosis|food web|cell membrane|natural selection|enzyme|DNA replication|细胞|染色体|光合作用|基因|遗传|种群|生物|生态系统|酵母|神经递质",
    "electrical": r"kirchhoff|op.amp|amplifier|resistor|capacitor|impedance|circuit|transistor|diode|inductor|transformer winding|电路|电阻|电容|二极管|变压器|滤波|放大器|集成电路|电源|示波器",
    "mechanical": r"gear ratio|gear train|camshaft|crankshaft|free.body diagram|shear force|bending moment|stress.strain|mechanism|fluid mechanics|bearing assembly|truss member|rankine cycle|机械|轴承|齿轮|机构|连杆|弯矩|梁的|剪力|力矩|应力|阀门|疲劳强度",
    "computer_science": r"algorithm|pseudocode|binary tree|linked list|relational database|neural network|flowchart|source code|time complexity|computer network|python code|logic gate|graph traversal|算法|计算机|编程|流程图|二叉树|数据结构|数据库|代码|神经网络",
    "engineering": r"concrete|construction|structural engineering|building code|building section|floor plan|reinforced|civil engineering|engineering drawing|site plan|materials engineering|architecture|建筑|价值系数|工程图|投影图|平面布置图|混凝土|施工|钢筋|材料力学|给水|支座|截面|剖面图",
    "economics": r"marginal cost|supply curve|demand curve|market equilibrium|price elasticity|opportunity cost|monopoly|gross domestic|inflation|economics|indifference curve|经济|供求|需求曲线|供给曲线|边际|通货膨胀|垄断|国内生产总值|市场均衡|价格弹性|劳动力市场",
    "accounting": r"balance sheet|accrual|depreciation|amortization|accounting|inventory cost|journal entr|accounts (receivable|payable)|gross profit|income statement|general and administrative expense|operating expense|cost of (sales|goods sold)|会计|折旧|资产负债表|应收账款|存货成本|利润表|应付账款|借贷记账",
    "finance": r"bond yield|discount rate|compound interest|interest rate|dividend|cash flow|share repurchase|share capital|portfolio|investment return|capital budgeting|financial statement|股票|证券|金融|债券|利率|投资回报|投资收益|股利|每股|现金流|净现值|资本预算|融资|货币时间价值",
    "management": r"business strategy|operations management|management theory|leadership style|organizational structure|marketing strategy|human resources|customer segment|project schedule|stakeholder|市场营销|管理理论|人力资源|组织结构|企业战略|商业模式|项目进度|决策树|供应链",
    "anatomy": r"anatomy|skeleton|artery|vein|lobe|tibia|femur|anatomical|organ system|human heart|digestive system|nervous system|histology|解剖|骨骼|肌肉|动脉|静脉|胫骨|股骨|骨盆|消化系统|循环系统|脊髓|脑干|神经系统",
    "clinical": r"patient|diagnos|radiograph|clinical|symptom|lesion|fracture|tumou?r|surgery|ultrasound|病人|患者|诊断|手术|临床|症状|肿瘤|病变|骨折|超声|病史|治疗|查体|医学影像",
    "pharmacy_health": r"pharmac|dosage|medication|public health|vaccination|epidemiolog|healthcare|drug interaction|药物|药理|剂量|处方|疫苗|流行病学|公共卫生|传染病防控|药代动力学|药品|免疫接种",
    "history": r"dynasty|empire|historical|revolution|medieval|world war|archaeolog|colonial|朝代|历史|革命|王朝|帝国|古代|抗日|起义|清朝|明朝|秦朝|唐朝|宋朝|洋务运动|文物|战争",
    "geography": r"latitude|longitude|topographic|tectonic|geograph|climate zone|prevailing wind|river basin|map scale|which country|which (continent|ocean)|geologic|季风|经纬|纬度|经度|等高线|气候|地形|洋流|河流|国界|降水|山脉|板块|半球|晨昏线|地理",
    "psychology": r"psycholog|cognitive bias|classical conditioning|operant conditioning|working memory|attachment style|心理|认知|条件反射|记忆曲线|人格|情绪|奥苏贝尔|皮亚杰|动机理论|心理学实验|心理实验",
    "social_education": r"sociolog|socialization|curriculum|pedagog|learning theory|classroom instruction|population pyramid|population growth|civil rights|社会|教育|教学|人口|法律|政治|文化|政府|宪法|课程|师生|法治",
    "fine_art": r"oil painting|art history|painting style|famous painter|fine art|baroque|artwork|fresco|impressionis|sculpture|art movement|画家|绘画风格|美术|油画|雕塑|艺术风格|艺术家|国画|作品风格|书法|水墨",
    "design": r"graphic design|industrial design|interior design|typograph|color palette|visual identity|affordance|composition principle|产品设计|产品造型|审美原则|室内设计|平面设计|服装设计|设计原则|造型设计|色彩搭配|标志设计|标志设计|海报设计|视觉传达|人机工程|设计要素|通用技术|色彩构成|版式设计|工业设计|产品的设计",
    "music": r"musical notation|chord progression|key signature|sheet music|piano|orchestra|treble clef|bass clef|musical rhythm|music theory|音乐|乐谱|音符|音乐节拍|和弦进行|调式|钢琴|旋律|乐曲|乐谱小节",
    "recognition": r"what color|what (animal|object|brand|type of bird)|which (kind|type) of|how many (people|cars|birds|animals)|颜色|什么动物|图中人物",
    "spatial": r"to the (left|right) of|in front of|directly behind|above or below|relative position|spatial relation|空间关系|正方体.*展开|左边|右边|上方|下方",
    "ocr_document": r"(what|which) (word|letter|number|text) (is|appears)|written on|printed on|document|invoice|receipt|文本|文字|文字内容",
    "charts_visual": r"chart|plot|bar graph|pie graph|figure pattern|line graph|表格|统计图|折线图|柱状图|扇形图|规律|最恰当的一项",
}
PATTERNS = {key: re.compile(pattern.lower()) for key, pattern in KEYWORDS.items()}
SPECIALTY = tuple(QUOTAS)[:22]
GEOMETRY = re.compile(
    r"pythagor|perpendicular bisector|congruent triangles|area of (the |a )?(triangle|rectangle)"
    r"|直角三角形|全等三角形|圆周角|垂径定理|平行四边形|等腰三角形"
    r"|求.*(?:面积|周长|线段).*长|圆.*直径.*弦|circle.{0,180}chord"
)
STATISTICS = re.compile(
    r"中位数|众数|频率分布直方图|回归方程|标准差|"
    r"median of (?:this|the) distribution|standard deviation of|least squares regression"
)
EXACT = {"mathematics": "math", "spatial": "spatial"}
EXACT.update({key.replace("_", " "): key for key in QUOTAS})


def classify(question, metadata=""):
    meta = metadata.lower().strip()
    if meta in EXACT:
        return EXACT[meta], "metadata"
    # Count distinct evidence, preferring specialized fields over general tasks.
    question = question.lower()
    matches = {key: len({m.group() for m in PATTERNS[key].finditer(question)})
               for key in QUOTAS}
    if not meta and GEOMETRY.search(question):
        return "math", "question"
    if not meta and STATISTICS.search(question):
        return ("charts_visual" if matches["charts_visual"] else "math"), "question"
    if meta == "science":
        candidates = ("physics", "chemistry", "biology", "electrical", "mechanical",
                      "anatomy", "clinical", "pharmacy_health", "geography")
    elif meta == "chart/table/doc":
        candidates = ("accounting", "finance", "management", "economics", "ocr_document", "charts_visual")
    else:
        candidates = SPECIALTY
    ranked = sorted(candidates, key=matches.get, reverse=True)
    if matches[ranked[0]] > matches[ranked[1]]:
        return ranked[0], "question"
    if matches[ranked[0]]:
        return None, None
    if meta in {"logic/game/puzzle", "chart/table/doc"}:
        return "charts_visual", "metadata"
    ranked = sorted(tuple(QUOTAS)[22:], key=matches.get, reverse=True)
    if matches[ranked[0]] > matches[ranked[1]]:
        return ranked[0], "question"
    return None, None
