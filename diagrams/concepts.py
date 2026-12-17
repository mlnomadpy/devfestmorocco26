"""Additional illustrated explanations. Page IDs refer to the original outline."""

from concurrent.futures import ThreadPoolExecutor

import draw


def page(i, caption, tex):
    draw.add(
        "c" + str(i),
        660,
        236,
        tex
        + r"""
\draw[rail](12,39)--(648,39);
\txt{330}{16}{white}{16}{"""
        + caption
        + "}",
    )


page(
    "6b",
    "A separate force limit stops the gripper even if the policy wants to squeeze harder.",
    r"""
\foreach \x/\lab/\d in {96/Too loose/52,330/Just enough/39,564/Too tight/29}{
\tile{\x}{153}{1.55}{ice}
\draw[dim,line width=7pt] (\x-\d,176)--(\x-\d,130) (\x+\d,176)--(\x+\d,130);
\txt{\x}{93}{white}{17}{\lab}}
\go{96}{135}{96}{111}{gold}
\draw[gold,line width=2pt](56+510,187)--(554,157)--(570,148)--(560,119);
\txt{330}{60}{ice}{18}{$r=\mathbf{1}[\mathrm{fit}]-\lambda_1\,\mathrm{damage}-\lambda_2\,\mathrm{gap}-\lambda_3\,\mathrm{time}$}
""",
)
page(
    8,
    r"At a 1\% crack rate, random inspection finds one crack per 100 pieces on average.",
    r"""
\foreach \i in {0,...,9}{\foreach \j in {0,...,9}{\fill[sky](55+17*\i,57+17*\j)rectangle ++(13,13);}}
\fill[gold](174,91) rectangle ++(13,13);
\draw[gold,thick](180,98)circle(12pt);
\draw[gold,thick](193,98)--(248,98)--(285,126);
\txt{459}{176}{gold}{33}{1 cracked piece}
\txt{459}{126}{ice}{24}{99 sound pieces}
\txt{459}{76}{dim}{15}{Illustrative workshop sample}
""",
)
page(
    "8b",
    "Even a detector that catches 9 of 10 cracks sends mostly sound pieces for review.",
    r"""
\stag{25}{218}{dim}{EXAMPLE BATCH OF 1,000 PIECES}
\txt{115}{158}{gold}{19}{10 cracked}
\txt{115}{88}{ice}{19}{990 sound}
\go{199}{158}{275}{158}{gold}
\go{199}{88}{275}{88}{ice}
\txt{331}{184}{gold}{15}{90\% recall}
\txt{331}{114}{ice}{15}{5\% false alarms}
\fill[gold](289,146)rectangle ++(52,23);
\fill[ice](289,76)rectangle ++(286,23);
\txt{378}{158}{gold}{18}{9}
\txt{608}{88}{ice}{18}{$\approx50$}
""",
)
page(
    13,
    "At 1 DH per review, spend the reserve only if the next round improves the detector.",
    r"""
\stag{30}{215}{dim}{1,000 DH FOR EXPERT TIME}
\foreach \x/\w/\c/\v/\lab in {30/120/ice/200/Validation,150/180/dim/300/First labels,330/300/gold/500/Reserve}{
\fill[\c](\x,108)rectangle ++(\w,57);
\txt{\x+\w/2}{136}{black}{21}{\v}
\txt{\x+\w/2}{80}{white}{16}{\lab}}
\foreach \x in {390,450,510,570}{\draw[black,thick](\x,108)--(\x,165);}
\txt{480}{192}{gold}{15}{Five rounds of 100}
""",
)
page(
    22,
    "Break-even tasks = 900 DH up front divided by savings per task.",
    r"""
\foreach \n/\y/\col/\v in {3/170/ice/300,9/87/gold/100}{
\txt{99}{\y}{\col}{21}{\v\ DH saved}
\foreach \i in {1,...,\n}{\fill[\col](182+351/\n*\i-351/\n,\y-15)rectangle ++(351/\n-3,30);}
\txt{593}{\y}{white}{18}{\n\ tasks}}
\sub{99}{139}{400 training labels}
\sub{99}{56}{600 training labels}
""",
)
page(
    23,
    "Each GPU holds the whole model. Every step must synchronize gradients.",
    r"""
\stag{30}{214}{dim}{ONE BATCH}
\foreach \y/\c in {180/ice,129/gold,78/sky}{
\tile{70}{\y}{.86}{\c}\go{105}{\y}{194}{\y}{rail}
\txt{278}{\y}{white}{18}{Model copy}
\draw[flow,\c](353,\y)--(395,\y)--(395,129)--(454,129);}
\txt{540}{145}{ice}{19}{Average gradients}
\txt{540}{110}{dim}{15}{Update every copy}
""",
)
page(
    "23b",
    "Sharding saves memory. Both approaches add traffic between GPUs.",
    r"""
\stag{20}{215}{ice}{SHARD MODEL STATE}
\stag{357}{215}{gold}{SPLIT THE COMPUTATION}
\foreach \i in {0,1,2}{
\txt{62+94*\i}{173}{white}{16}{GPU \i}
\foreach \j in {0,1,2}{\fill[deep](23+94*\i+25*\j,105)rectangle ++(22,44);}
\fill[ice](23+119*\i,105)rectangle ++(22,44);
\txt{389+100*\i}{173}{white}{16}{GPU \i}
\foreach \j in {0,1,2}{\fill[gold](366+100*\i+15*\j,105)rectangle ++(9,44);}}
\go{421}{127}{452}{127}{gold}\go{522}{127}{553}{127}{gold}
\sub{158}{74}{Gather parameters when needed}
\sub{487}{74}{Pass activations between stages}
""",
)
page(
    25,
    "Compare this mix with 100 random reviews on the same held-out batch.",
    r"""
\foreach \i in {0,...,19}{\foreach \j in {0,...,4}{
\pgfmathtruncatemacro{\n}{5*\i+\j}
\def\c{ice}\ifnum\n>59 \def\c{gold}\fi\ifnum\n>84 \def\c{dim}\fi
\fill[\c](32+30*\i,217-18*\j)circle(6pt);}}
\foreach \x/\c/\v/\lab in {141/ice/60/Borderline scores,340/gold/25/Rare cuts,531/dim/15/Random checks}{
\txt{\x}{102}{\c}{25}{\v}\txt{\x}{71}{white}{16}{\lab}}
""",
)
page(
    27,
    "Reuse the label only if the transformed image still shows the crack.",
    r"""
\foreach \x/\a/\lab in {90/0/Original,330/90/Quarter turn,570/0/Tight crop}{
\begin{scope}[shift={(\x,153)},rotate=\a]
\tile{0}{0}{2.6}{ice}
\draw[gold,line width=3pt](58,30)--(46,37)--(39,31)--(27,48)--(26,58);
\end{scope}
\txt{\x}{70}{white}{17}{\lab}}
\fill[black](510,181)rectangle(635,220);
\fill[black](602,90)rectangle(635,220);
\draw[gold,thick](510,93)rectangle(602,181);
\go{174}{152}{245}{152}{rail}\go{417}{152}{485}{152}{rail}
""",
)
page(
    29,
    "Only the crack label requires the maâlem to inspect this piece.",
    r"""
\foreach \y/\a/\b/\c in {192/Expert inspection/Crack label/gold,126/Original photo/Missing pixels/ice,60/Teacher network/Hidden features/ice}{
\txt{292}{\y}{\c}{18}{\a}\go{394}{\y}{464}{\y}{rail}\txt{553}{\y}{white}{18}{\b}}
\tile{89}{192}{1}{ice}
\begin{scope}[shift={(89,126)},scale=.73]\mask{0}{0}\end{scope}
\begin{scope}[shift={(89,60)},scale=.73]\mask{0}{0}\end{scope}
\foreach \y in {192,126,60}{\go{136}{\y}{184}{\y}{rail}}
""",
)
page(
    40,
    "Our experiment used shifted still images. Real video would test motion over time.",
    r"""
\foreach \x/\lab in {99/I-JEPA,330/data2vec,561/V-JEPA}{\txt{\x}{207}{ice}{19}{\lab}}
\mask{99}{135}
\foreach \j in {0,1,2}{\draw[ice,fill=deep](271+12*\j,143-23*\j)rectangle ++(91,19);\foreach \i in {1,...,5}{\fill[ice](258+12*\j+17*\i,148-23*\j)rectangle ++(10,9);}}
\foreach \x in {495,538,581}{\tile{\x}{132}{.87}{ice}\fill[gold](\x-10,132) rectangle ++(17,17);}
\sub{99}{71}{Hidden image blocks}\sub{330}{71}{Average of teacher layers}\sub{561}{71}{Hidden regions across frames}
""",
)
page(
    43,
    "A larger batch costs memory. A longer queue can contain stale features.",
    r"""
\stag{12}{207}{ice}{SIMCLR}
\stag{12}{115}{gold}{MOCO V2}
\foreach \i in {0,...,6}{\tile{203+47*\i}{183}{.84}{ice}
\pgfmathtruncatemacro{\k}{100-11*\i}
\tile{203+47*\i}{91}{.84}{gold!\k!rail}}
\sub{78}{180}{Current batch}
\sub{78}{89}{Feature queue}
\go{175}{56}{548}{56}{gold}
\txt{593}{56}{gold}{13}{Older}
\go{533}{182}{575}{182}{ice}\txt{609}{182}{ice}{16}{Now}
""",
)
page(
    46,
    "Both train on two views. Only BYOL maintains a separate moving copy.",
    r"""
\foreach \y/\lab/\target in {179/BYOL/Moving teacher,91/SimSiam/Shared encoder}{
\txt{69}{\y}{ice}{20}{\lab}
\tile{167}{\y}{.84}{ice}
\go{197}{\y}{237}{\y}{rail}
\txt{285}{\y}{white}{16}{Predictor}
\go{337}{\y}{408}{\y}{gold}
\draw[gold,line width=3pt](413,\y-14)--(413,\y+14);
\txt{513}{\y}{white}{16}{\target}
\tile{621}{\y}{.84}{sky}}
\txt{400}{135}{gold}{13}{Stop gradient at the target}
""",
)
page(
    48,
    "If every image maps to one vector, the inspector cannot tell the pieces apart.",
    r"""
\foreach \y in {186,83}{\tile{85}{\y}{1.2}{ice}\go{135}{\y}{209}{\y}{rail}}
\draw[gold,line width=3pt](72,212)--(81,192)--(69,175)--(79,159);
\txt{280}{186}{white}{17}{Encoder}
\txt{280}{83}{white}{17}{Encoder}
\go{340}{186}{468}{139}{gold}\go{340}{83}{468}{131}{gold}
\fill[gold](484,135)circle (8pt);
\txt{563}{135}{gold}{18}{Same code}
\txt{414}{201}{ice}{19}{$\|z_1-z_2\|^2=0$}
""",
)
page(
    51,
    "The training target can change even when the input photo stays the same.",
    r"""
\foreach \x/\lab in {110/DeepCluster,330/SwAV,550/DINO}{\txt{\x}{211}{ice}{18}{\lab}}
\foreach \x/\y in {66/100,81/107,85/90,140/159,132/130,151/139,156/152}{\fill[sky](\x,\y)circle(5pt);}
\draw[gold,thick](143,144)circle(29pt);\txt{144}{145}{white}{15}{2}
\foreach \x/\y in {295/165,364/165,330/103}{\draw[rail](\x,\y)circle(14pt);}
\go{330}{142}{302}{159}{gold}\go{330}{142}{354}{159}{ice}
\fill[ice](330,142)circle(5pt);
\foreach \x/\h in {487/20,518/71,549/30,580/10}{\fill[gold](\x,96)rectangle ++(23,\h);}
\sub{110}{62}{Cluster ID}\sub{330}{62}{Balanced assignment}\sub{550}{62}{Teacher probabilities}
""",
)
page(
    54,
    "A whole-image match can miss a hairline crack. Patch targets keep local detail in play.",
    r"""
\tile{90}{138}{1.96}{ice}
\draw[flow,ice](153,138)--(204,138)|-(271,185);
\draw[flow,gold](153,138)--(204,138)|-(271,91);
\tile{320}{185}{1.06}{ice}
\mask{320}{91}
\txt{491}{185}{ice}{18}{Whole image}
\sub{491}{158}{Match across crops}
\txt{491}{91}{gold}{18}{Hidden patches}
\sub{491}{65}{Match each teacher target}
""",
)
page(
    66,
    "A frozen probe is cheap. Fine-tuning can recover cues the probe cannot read.",
    r"""
\stag{13}{217}{ice}{FROZEN}\stag{103}{217}{gold}{TRAINABLE}
\foreach \y/\lab/\c/\k in {175/Linear probe/ice/0,121/LoRA/ice/1,67/Full fine-tuning/gold/2}{
\txt{95}{\y}{white}{17}{\lab}
\foreach \i in {0,1,2,3,4,5}{
\fill[\c](208+\i*45,\y-12)rectangle ++(37,24);
\ifnum\k=1 \fill[gold](208+\i*45,\y-12)rectangle ++(6,24);\fi}
\go{490}{\y}{529}{\y}{rail}
\txt{580}{\y}{gold}{16}{Head}}
""",
)
page(
    68,
    "Small distances help only if different pieces can still land in different places.",
    r"""
\stag{23}{213}{ice}{TWO VIEWS OF ONE PIECE}
\tile{88}{133}{1.23}{ice}
\begin{scope}[shift={(208,133)},rotate=32]\tile{0}{0}{1.23}{sky}\end{scope}
\go{263}{133}{361}{133}{rail}
\draw[rail](412,85)--(616,85) (412,85)--(412,195);
\fill[ice](478,143)circle(6pt);\fill[gold](525,161)circle(6pt);
\draw[white,dashed](484,145)--(519,159);
\txt{472}{161}{ice}{16}{$u$}\txt{541}{174}{gold}{16}{$u'$}
\txt{337}{60}{white}{20}{$A=\mathrm{E}\,\|u-u'\|^2$}
""",
)
page(
    "68b",
    "More negative uniformity scores indicate greater spread on the unit sphere.",
    r"""
\foreach \x/\lab in {140/Collapsed,520/Spread out}{
\draw[rail,thick](\x,145)circle(56pt);
\txt{\x}{60}{white}{17}{\lab}}
\foreach \a in {0,30,...,330}{
\fill[ice] ({520+56*cos(\a)},{145+56*sin(\a)})circle(4pt);
\fill[gold] ({140+56*cos(48+.03*\a)},{145+56*sin(48+.03*\a)})circle(4pt);}
\txt{330}{160}{dim}{14}{Uniformity}
\txt{330}{127}{ice}{17}{$U=\log\mathrm{E}\,e^{-2\|u-v\|^2}$}
""",
)
page(
    69,
    "A model can use many directions for glaze color alone. Test for crack information too.",
    r"""
\foreach \x/\rank in {92/1,570/4}{
\txt{\x}{68}{white}{17}{RankMe = \rank}
\draw[rail](\x-63,98)--(\x+63,98);}
\fill[gold](43,98)rectangle ++(20,108);
\foreach \i in {0,1,2,3}{\fill[ice](520+27*\i,98)rectangle ++(20,27);}
\txt{330}{185}{dim}{15}{Singular value shares}
\txt{330}{141}{white}{19}{$p_i=\sigma_i/\sum_j\sigma_j$}
\txt{330}{92}{ice}{19}{$\mathrm{RankMe}=\exp(-\sum_i p_i\log p_i)$}
""",
)
page(
    71,
    "The full study used a linear probe. We checked nearest neighbors in the pilot.",
    r"""
\txt{160}{214}{ice}{17}{Weighted neighbors}
\txt{491}{214}{ice}{17}{Linear probe}
\foreach \x in {152,488}{
\foreach \a/\b in {-84/23,-37/20,-10/33,-67/-7,-43/-31,-16/5}{\fill[ice](\x+\a,141+\b)circle(5pt);}
\foreach \a/\b in {20/25,40/6,28/-26,84/20,67/-13,73/9}{\fill[gold](\x+\a,141+\b)circle(5pt);}}
\draw[white,dashed](122,143)circle(39pt);\txt{122}{143}{white}{18}{?}
\draw[white,thick](484,91)--(499,189);
\txt{157}{64}{white}{16}{$w_i=\exp(\cos(z,z_i)/0.07)$}
\txt{490}{64}{white}{16}{$P(\mathrm{mark}\mid z)=\sigma(w^\top z+b)$}
""",
)
page(
    72,
    "Every encoder started from random weights and trained for 200 epochs.",
    r"""
\foreach \x/\n/\lab in {70/25/Objectives,238/2/Backbones,413/3/Seeds,581/150/Encoders}{
\txt{\x}{146}{ice}{42}{\n}
\txt{\x}{93}{white}{18}{\lab}}
\foreach \x in {154,327}{\txt{\x}{146}{dim}{30}{$\times$}}
\txt{496}{146}{gold}{30}{$=$}
""",
)
page(
    "72b",
    "150 encoders each faced nine tests, giving 1,350 evaluations.",
    r"""
\txt{98}{134}{ice}{20}{One encoder}
\foreach \y/\n in {190/32,133/128,76/512}{
\draw[flow,rail](176,134)--(202,134)|-(242,\y);
\txt{295}{\y}{white}{16}{\n\ labels}
\foreach \x/\lab/\col in {399/Probe/ice,487/Full rate/gold,589/Low rate/gold}{
\fill[\col](\x,\y+8)circle(5pt);\txt{\x}{\y-13}{\col}{13}{\lab}}}
""",
)
page(
    79,
    "The detector missed both limits, even with a simulated AUROC of 0.955.",
    r"""
\foreach \y/\lab/\n/\m in {173/Missed cracks/39/22,91/False alarms/15/11}{
\txt{98}{\y}{white}{18}{\lab}
\fill[gold](204,\y-13)rectangle ++(9*\n,26);
\draw[ice,line width=3pt](204+9*\m,\y-18)--(204+9*\m,\y+18);
\txt{204+9*\m}{\y+32}{ice}{14}{Limit \m}
\txt{235+9*\n}{\y}{gold}{18}{\n}}
\sub{523}{71}{Approximate means per 229}
""",
)
page(
    82,
    "47 similar-design groups crossed the old split. We now keep each group together.",
    r"""
\foreach \x/\lab in {165/Old split,501/Grouped split}{
\txt{\x}{213}{white}{19}{\lab}
\draw[rail,dashed](\x,192)--(\x,88);
\sub{\x-74}{68}{Train}\sub{\x+74}{68}{Test}}
\tile{90}{135}{1.28}{ice}
\begin{scope}[shift={(239,135)},rotate=22]\tile{0}{0}{1.28}{ice}\end{scope}
\go{308}{135}{360}{135}{rail}
\tile{403}{135}{.96}{ice}
\begin{scope}[shift={(458,135)},rotate=22]\tile{0}{0}{.96}{ice}\end{scope}
\fill[gold](539,124) rectangle (607,146);\fill[gold](562,101) rectangle (584,169);
""",
)
page(
    "82b",
    "Training views change at each step. Validation and test images stay fixed.",
    r"""
\foreach \x/\a/\col/\lab in {86/0/ice/Fixed,249/90/sky/New view,412/0/ice/New crack,575/90/sky/Both}{
\begin{scope}[shift={(\x,144)},rotate=\a]
\tile{0}{0}{1.96}{\col}
\ifnum\x>300 \draw[gold,very thick] (-40,-2)--(-20,10)--(0,-5)--(12,8)--(41,4);
\else \draw[gold,very thick] (-33,43)--(-17,17)--(-21,4)--(14,-31);\fi
\end{scope}
\txt{\x}{72}{white}{17}{\lab}}
""",
)

if __name__ == "__main__":
    pages = [(k, v) for k, v in draw.jobs.items() if str(k).startswith("c")]
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(draw.generate, pages))
