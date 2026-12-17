"""Build the workshop talk diagrams with TikZ and Poppler. Run from this directory."""

import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

preamble = r"""
\documentclass[tikz,border=0pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{lmodern,amsmath}
\usetikzlibrary{arrows.meta,calc,shapes.geometric}
\definecolor{ice}{HTML}{87ECFC}
\definecolor{gold}{HTML}{FFBE70}
\definecolor{dim}{HTML}{B5C7D3}
\definecolor{rail}{HTML}{557582}
\definecolor{deep}{HTML}{14242A}
\definecolor{sky}{HTML}{186D88}
\newcommand{\fnt}[1]{\fontsize{#1}{#1}\selectfont}
\begin{document}
\begin{tikzpicture}[x=1pt,y=1pt,every node/.style={text=white,font=\sffamily\bfseries\fnt{15},align=center,inner sep=0pt},flow/.style={line width=1.45pt,-{Stealth[length=6pt,width=6pt]},rounded corners=6pt},line cap=round,line join=round]
\newcommand{\txt}[5]{\node[text=#3,font=\sffamily\bfseries\fnt{#4}] at (#1,#2) {#5};}
\newcommand{\sub}[3]{\node[text=dim,font=\sffamily\fnt{13}] at (#1,#2) {#3};}
\newcommand{\stag}[4]{\node[anchor=west,text=#3,font=\ttfamily\bfseries\fnt{12}] at (#1,#2) {#4};}
\newcommand{\go}[5]{\draw[flow,#5] (#1,#2)--(#3,#4);}
\newcommand{\markat}[4]{\begin{scope}[shift={(#1,#2)}]
\draw[#3,line width=1.35pt,fill=#3!11!black] (90:19pt) \foreach \a in {135,180,...,405}{--(\a:19pt)}--cycle;
\node[text=#3] at (0,0) {#4};\end{scope}}
\newcommand{\tile}[4]{\begin{scope}[shift={(#1,#2)},scale=#3]
\fill[deep] (-23,-23) rectangle (23,23);
\foreach \a in {0,45,...,315}{\fill[#4,rotate=\a] (0,21)--(5,9)--(0,5)--(-5,9)--cycle;}
\fill[gold] (0,0) circle (3pt);
\end{scope}}
\newcommand{\mask}[2]{\tile{#1}{#2}{1.3}{ice}
\fill[rail] (#1,#2) rectangle ++(30,30);\txt{#1+15}{#2+15}{white}{17}{?}}
"""
jobs = {}


def add(i, w, h, body):
    jobs[i] = (
        preamble
        + rf"""
\path[use as bounding box] (0,0) rectangle ({w},{h});
\clip (0,0) rectangle ({w},{h});
\fill[black] (0,0) rectangle ({w},{h});
"""
        + body
        + "\n"
        + r"\end{tikzpicture}\end{document}"
    )


add(
    7,
    660,
    236,
    r"""
\stag{10}{220}{dim}{AFTER GLAZING}
\tile{43}{132}{1.18}{ice}
\txt{43}{86}{white}{15}{Fire tile}
\go{80}{132}{118}{132}{rail}
\begin{scope}[shift={(154,132)}]
\draw[ice,dashed,line width=1pt](-26,-26) rectangle (26,26);
\draw[ice,thick] (90:22pt) \foreach \a in {135,180,...,405}{--(\a:22pt)}--cycle;
\draw[gold,line width=2pt](-8,27)--(27,-8);
\end{scope}
\txt{154}{86}{white}{15}{Map and cut}
\go{189}{132}{230}{132}{rail}
\begin{scope}[shift={(278,132)}]
\draw[gold,line width=1.5pt] (0,0) circle (31pt);
\draw[gold,line width=4pt] (23,-23)--(35,-35);
\draw[white,line width=1.8pt] (-4,22)--(0,10)--(-6,4)--(4,-8)--(1,-22) (-6,4)--(-16,0);
\end{scope}
\txt{278}{78}{gold}{16}{Crack score}
\draw[flow,ice] (321,132)--(357,132)|-(430,184);
\draw[flow,gold] (321,132)--(357,132)|-(430,79);
\stag{444}{209}{ice}{LOW RISK}
\node[anchor=west] at (444,184) {Robot places the piece};
\node[anchor=west,text=dim,font=\sffamily\fnt{13}] at (444,162) {Camera checks the fit};
\stag{444}{104}{gold}{FLAGGED OR UNCERTAIN}
\node[anchor=west] at (444,79) {Maâlem inspects the piece};
\node[anchor=west,text=dim,font=\sffamily\fnt{13}] at (444,57) {Record the decision before release};
\draw[rail] (10,35)--(650,35);
\txt{330}{14}{white}{15}{Audit a sample of passes too. Otherwise a missed crack leaves no record.}
""",
)
add(
    16,
    660,
    236,
    r"""
\stag{10}{218}{dim}{TWO TASKS}\stag{205}{218}{gold}{EXPERT TIME}\stag{378}{218}{gold}{COMPUTE}\stag{552}{218}{ice}{TEST}
\foreach \y/\job/\what/\model/\n in {161/Cracks/Mark defects/Train detector/1,81/Shapes/Name shapes/Train sorter/2}{
\markat{29}{\y}{ice}{\n}
\txt{101}{\y}{white}{17}{\job}
\go{148}{\y}{188}{\y}{rail}
\txt{248}{\y}{gold}{16}{\what}
\go{311}{\y}{350}{\y}{rail}
\txt{416}{\y}{white}{16}{\model}
\sub{416}{\y-21}{Random weights}
\go{485}{\y}{524}{\y}{rail}
\txt{586}{\y}{ice}{16}{Check quality}
}
\draw[rail] (10,35)--(650,35);
\txt{330}{14}{white}{15}{For a single task, starting from scratch can still be the cheapest option.}
""",
)
add(
    17,
    660,
    236,
    r"""
\stag{10}{218}{ice}{SHARED COST}\stag{346}{218}{gold}{TASK LABELS}\stag{548}{218}{ice}{TEST}
\tile{49}{132}{1.25}{ice}
\txt{49}{83}{white}{15}{Raw photos}
\go{92}{132}{143}{132}{ice}
\foreach \i in {0,1,2}{\draw[ice,fill=deep,line width=1pt] (181+\i*7,112+\i*4) rectangle ++(36,36);}
\txt{206}{83}{ice}{16}{Pretrain once}
\draw[flow,ice] (244,132)--(286,132)|-(338,172);
\draw[flow,ice] (244,132)--(286,132)|-(338,91);
\txt{418}{172}{gold}{16}{Crack labels}
\sub{418}{151}{Fine-tune detector}
\txt{418}{91}{gold}{16}{Shape labels}
\sub{418}{70}{Fit a classifier}
\foreach \y in {172,91}{\go{493}{\y}{524}{\y}{rail}\txt{586}{\y}{ice}{16}{Check quality}}
\draw[rail] (10,35)--(650,35);
\txt{330}{14}{white}{15}{Hold out whole batches first. Each task still needs its own labels and quality test.}
""",
)
add(
    31,
    660,
    236,
    r"""
\stag{10}{211}{ice}{AUTOENCODER}\stag{10}{108}{gold}{GAN}
\tile{63}{165}{.90}{ice}
\go{99}{165}{144}{165}{rail}
\txt{196}{165}{white}{16}{Encode}
\go{244}{165}{292}{165}{rail}
\markat{325}{165}{ice}{$z$}
\go{356}{165}{401}{165}{rail}
\txt{449}{165}{white}{16}{Decode}
\go{496}{165}{545}{165}{rail}
\tile{581}{165}{.90}{ice}
\sub{581}{130}{Rebuild input}
\txt{58}{56}{white}{15}{Noise}
\go{92}{56}{128}{56}{rail}
\txt{185}{56}{gold}{16}{Generate}
\go{240}{56}{286}{56}{gold}
\tile{316}{56}{.70}{gold}
\tile{316}{104}{.70}{ice}
\sub{263}{104}{Real}
\draw[flow,ice] (344,104)--(368,104)|-(408,86);
\draw[flow,gold] (344,56)--(368,56)|-(408,74);
\txt{462}{80}{white}{16}{Discriminate}
\go{520}{80}{545}{80}{rail}
\txt{598}{80}{gold}{15}{Real or fake?}
\txt{330}{13}{dim}{14}{A decoder costs compute. A generator can miss rare defects.}
""",
)
add(
    32,
    573,
    84,
    r"""
\pgfmathsetseed{681}
\foreach \x/\n/\lab in {45/0/{x_0},200/45/{x_t},355/140/{x_{t+1}},520/420/{x_T}}{
\tile{\x}{51}{1}{ice}
\ifnum\n>0
\foreach \i in {1,...,\n}{\fill[white!65!black,opacity=.8] (\x+44*rnd-22,29+44*rnd) rectangle ++(3,3);}
\fi
\txt{\x}{11}{white}{14}{$\lab$}}
\foreach \i/\j in {80/165,235/320,390/485}{\go{\i}{61}{\j}{61}{gold}\go{\j}{43}{\i}{43}{ice}}
\txt{123}{74}{gold}{12}{Add noise}
\txt{440}{28}{ice}{12}{Denoise}
""",
)
add(
    34,
    312,
    170,
    r"""
\mask{36}{85}
\sub{36}{34}{Context}
\draw[flow,ice](73,85)--(94,85)|-(126,143);
\go{73}{85}{126}{85}{ice}
\draw[flow,ice](73,85)--(94,85)|-(126,27);
\foreach \y/\method/\task in {143/MAE/Pixels,85/BEiT/Token ID,27/I-JEPA/Features}{
\txt{161}{\y}{ice}{14}{\method}\go{194}{\y}{220}{\y}{rail}\txt{263}{\y}{white}{14}{\task}}
""",
)
add(
    35,
    319,
    190,
    r"""
\stag{4}{171}{ice}{VISIBLE PATCHES}
\tile{46}{104}{1.3}{ice}
\fill[rail](16,104)rectangle(76,134);
\fill[rail](46,74)rectangle(76,104);
\foreach \x/\y in {31/119,61/119,61/89}{\txt{\x}{\y}{white}{15}{?}}
\go{86}{104}{118}{104}{ice}
\foreach \y/\w in {82/29,94/43,106/31,118/51,130/38}{\fill[ice] (130,\y) rectangle ++(\w,5);}
\go{192}{104}{230}{104}{ice}
\tile{271}{104}{1.3}{ice}
\draw[gold,line width=1.5pt](241,104)--(241,134)--(301,134)--(301,74)--(271,74)--(271,104)--cycle;
\sub{45}{49}{Input}
\sub{157}{49}{Encoding}
\sub{271}{49}{Pixels}
\txt{160}{15}{gold}{13}{Score only the hidden region}
""",
)
add(
    36,
    323,
    169,
    r"""
\stag{5}{151}{ice}{ORIGINAL PATCH}
\tile{44}{99}{1.3}{ice}
\draw[gold,line width=2pt](44,99)rectangle ++(30,30);
\go{86}{99}{119}{99}{rail}
\foreach \i in {0,1,2,3}{\foreach \j in {0,1,2,3}{
\pgfmathtruncatemacro{\k}{15+mod(7*\i+17*\j,80)}
\fill[ice!\k!sky] (131+16*\i,70+16*\j)rectangle ++(13,13);}}
\draw[gold,line width=2pt] (146,101) rectangle ++(15,15);
\go{206}{99}{246}{99}{gold}
\markat{278}{99}{gold}{9}
\sub{44}{40}{Crop}
\sub{161}{40}{Codebook}
\sub{278}{40}{Token ID}
""",
)
add(
    39,
    238,
    228,
    r"""
\mask{36}{177}
\tile{36}{52}{1.3}{ice}
\go{74}{177}{110}{177}{ice}
\go{74}{52}{110}{52}{gold}
\txt{172}{199}{ice}{14}{Predictor}
\txt{172}{30}{gold}{14}{Teacher}
\foreach \i/\v/\u in {0/11/9,1/19/17,2/8/10,3/14/15,4/21/18,5/8/8}{
\fill[ice] (132+14*\i,162)rectangle ++(9,\v);
\fill[gold] (132+14*\i,49)rectangle ++(9,\u);}
\go{172}{154}{172}{131}{ice}
\go{172}{77}{172}{99}{gold}
\txt{172}{115}{white}{13}{Match vectors}
\sub{36}{125}{Context}
\sub{36}{104}{Full tile}
""",
)
add(
    42,
    313,
    170,
    r"""
\stag{6}{153}{ice}{SAME PIECE}
\tile{44}{99}{1.12}{ice}
\begin{scope}[shift={(161,99)},rotate=26]\tile{0}{0}{1.12}{sky}\end{scope}
\go{79}{99}{97}{99}{ice}\go{122}{99}{104}{99}{ice}
\txt{101}{73}{ice}{13}{Pull}
\go{205}{99}{241}{99}{gold}
\txt{224}{73}{gold}{13}{Push}
\tile{275}{99}{1.1}{gold}
\sub{44}{37}{View A}
\sub{161}{37}{View B}
\sub{275}{37}{Other tile}
""",
)
add(
    49,
    323,
    161,
    r"""
\stag{6}{145}{dim}{CORRELATED}\stag{202}{145}{ice}{IDENTITY}
\foreach \i in {0,...,3}{\foreach \j in {0,...,3}{
\pgfmathtruncatemacro{\k}{15+mod(7*\i+36*\j,78)}
\fill[gold!\k!deep] (20+23*\i,33+23*\j)rectangle ++(20,20);
\fill[deep] (204+23*\i,33+23*\j)rectangle ++(20,20);}
\fill[ice] (204+23*\i,102-23*\i)rectangle ++(20,20);}
\go{130}{77}{185}{77}{ice}
\txt{161}{13}{white}{13}{Barlow Twins cross-correlation target}
""",
)
add(
    57,
    318,
    226,
    r"""
\stag{2}{210}{ice}{PHOTO}\stag{114}{210}{gold}{WORKSHOP NOTE}
\foreach \i/\lab in {0/Star,1/Cross,2/Square}{
\txt{137+65*\i}{181}{dim}{13}{\lab}
\ifnum\i=0 \tile{32}{147}{.74}{ice}\fi
\ifnum\i=1 \fill[gold](13,82)rectangle(51,94);\fill[gold](26,69)rectangle(38,107);\fi
\ifnum\i=2 \fill[sky](17,14)rectangle(47,44);\fi
\foreach \j in {0,1,2}{
\fill[deep](108+65*\i,5+59*\j)rectangle ++(58,48);}
\fill[ice!30!black](108+65*\i,123-59*\i)rectangle ++(58,48);
\txt{137+65*\i}{147-59*\i}{ice}{20}{$+$}}
\foreach \y in {147,88,29}{\go{59}{\y}{97}{\y}{ice}}
""",
)
add(
    58,
    302,
    215,
    r"""
\stag{5}{195}{ice}{IMAGE}\stag{108}{195}{dim}{NOTE}\stag{219}{195}{gold}{TARGET}
\foreach \y/\word/\v/\col in {150/Star/+1/ice,92/Cross/-1/gold,34/Square/-1/gold}{
\tile{36}{\y}{.85}{ice}
\txt{78}{\y}{dim}{17}{$+$}
\txt{133}{\y}{white}{16}{\word}
\go{175}{\y}{215}{\y}{rail}
\markat{247}{\y}{\col}{$\v$}}
""",
)
add(
    60,
    660,
    208,
    r"""
\stag{18}{187}{ice}{VISIBLE INPUTS}\stag{243}{187}{dim}{ONE MODEL}\stag{455}{187}{gold}{HELD-OUT TARGETS}
\tile{53}{126}{.97}{ice}
\txt{123}{126}{white}{15}{Image}
\txt{91}{57}{ice}{16}{Blue star}
\draw[flow,ice] (171,126)--(195,126)|-(235,105);
\draw[flow,ice] (171,57)--(195,57)|-(235,81);
\txt{321}{105}{white}{17}{Shared transformer}
\sub{321}{78}{Limited token budget}
\draw[flow,gold](411,105)--(431,105)|-(473,132);
\draw[flow,gold](411,81)--(431,81)|-(473,55);
\txt{550}{132}{gold}{16}{Depth tokens}
\txt{550}{55}{gold}{16}{Surface normals}
\txt{330}{12}{dim}{13}{Example with paired sensors and captions}
""",
)
add(
    63,
    470,
    179,
    r"""
\tile{40}{92}{1.13}{ice}
\draw[flow,ice](77,92)--(94,92)|-(126,139);
\draw[flow,gold](77,92)--(94,92)|-(126,45);
\txt{177}{139}{ice}{14}{Weak view}
\txt{177}{45}{gold}{14}{Strong view}
\go{233}{139}{276}{139}{ice}
\go{233}{45}{276}{45}{gold}
\txt{359}{139}{ice}{15}{Keep if $p_{\max}\geq\tau$}
\txt{359}{45}{white}{15}{Predict the same label}
\go{359}{120}{359}{63}{ice}
\txt{405}{93}{dim}{12}{Target}
\sub{40}{47}{Unlabeled}
""",
)


add(
    93,
    357,
    201,
    r"""
\stag{5}{186}{ice}{TARGET FROM THE PHOTO}
\mask{41}{139}
\go{82}{139}{129}{139}{ice}
\txt{188}{139}{white}{15}{Predict patch}
\go{245}{139}{284}{139}{ice}
\tile{318}{139}{1.12}{ice}
\draw[gold,line width=1.4pt](318,139)rectangle ++(26,26);
\stag{5}{83}{gold}{TARGET FROM THE EXPERT}
\tile{41}{39}{1.12}{ice}
\draw[white,thick](43,63)--(35,50)--(46,41)--(40,31)--(45,16);
\go{82}{39}{129}{39}{gold}
\txt{188}{39}{white}{15}{Inspect piece}
\go{245}{39}{284}{39}{gold}
\txt{318}{39}{gold}{15}{Crack}
""",
)


def generate(item):
    i, src = item
    out = Path("build")
    out.mkdir(exist_ok=True)
    (out / f"{i}.tex").write_text(src)
    log = subprocess.run(
        ["pdflatex", "-halt-on-error", "-interaction=nonstopmode", f"{i}.tex"],
        cwd=out,
        stdout=subprocess.PIPE,
        check=False,
    )
    if log.returncode:
        raise ValueError(log.stdout[-460:])
    subprocess.run(
        ["pdftocairo", "-singlefile", "-r", "260", "-png", f"{i}.pdf", str(i)],
        cwd=out,
        check=True,
    )


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(generate, jobs.items()))
