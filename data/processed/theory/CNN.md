---
source: ../data/raw/theory/CNN.pdf
ext: .pdf
pages: 19
---

# CNN

## Page 2

7-
Partie pratique
17
1-
INTRODUCTION
1.1-
Inspiration biologique
Un réseau de neurones convolutif (CNN, Convolutional Neural Network ou ConvNet) est un type de réseau
de neurones artificiels acyclique à propagation avant, dans lequel le motif de connexion entre les neurones
est inspiré par le cortex visuel des animaux. Les neurones de cette région du cerveau sont arrangés de
sorte à ce qu'ils correspondent à des régions (appelés champs réceptifs) qui se chevauchent lors du pavage
du champ visuel. Ils sont de plus organisés de manière hiérarchique, en couches (aire visuelle primaire V1,
secondaire V2, puis aires V3, V4, V5 et V6, gyrus temporal inférieur), chacune des couches étant spécialisée
dans une tâche, de plus en plus abstraite en allant de l'entrée vers la sortie. En simplifiant à l'extrême, une
fois que les signaux lumineux sont rec¸us par la rétine et convertis en potentiels d'action :
— L'aire primaire V1 s'intéresse principalement à la détection de contours, ces contours étant définis
comme des zones de fort contraste de signaux visuels rec¸us.
— L'aire V2 rec¸oit les informations de V1 et extrait des informations telles que la fréquence spatiale,
l'orientation, ou encore la couleur.
— L'aire V4, qui rec¸oit des informations de V2, mais aussi de V1 directement, détecte des caractéristiques
plus complexes et abstraites liées par exemple à la forme.
— Le gyrus temporal inférieur est chargé de la partie sémantique (reconnaissance des objets), à partir
des informations rec¸ues des aires précédentes et d'une mémoire des informations stockées sur des
objets.
L'architecture et le fonctionnement des réseaux convolutifs sont inspirés par ces processus biologiques.
Ces réseaux consistent en un empilage multicouche de perceptrons, dont le but est de prétraiter de petites
quantités d'informations. Les réseaux convolutifs ont de larges applications dans la reconnaissance d'image
et vidéo, les systèmes de recommandation et le traitement du langage naturel (voir section 6- pour quelques
exemples)
Un réseau convolutif se compose de deux types de neurones, agencés en couches traitant successivement
l'information. Dans le cas du traitement de données de type images, on a ainsi :
— des neurones de traitement, qui traitent une portion limitée de l'image (le champ réceptif) au travers
d'une fonction de convolution;
— des neurones de mise en commun des sorties dits d'agrégation totale ou partielle (pooling).
Un traitement correctif non linéaire est appliqué entre chaque couche pour améliorer la pertinence du
résultat. L'ensemble des sorties d'une couche de traitement permet de reconstituer une image intermédiaire,
dite carte de caractéristiques (feature map), qui sert de base à la couche suivante. Les couches et leurs
connexions apprennent des niveaux d'abstraction croissants et extraient des caractéristiques de plus en plus
haut niveau des données d'entrée.
Dans la suite, le propos sera illustré sur des images 2D en niveaux de gris, de taille n1 ×n2 :
I : [[1···n1]]×[[1···n2]]
→
R
(i, j)
7→
Ii,j
I sera indifféremment vue comme une fonction ou une matrice.

## Page 3

Pour reproduire la notion de champ réceptif, et ainsi permettre aux neurones de détecter des caractéristiques
de petite taille mais porteurs d'information, l'idée est de laisser un neurone caché voir et traiter seulement
une petite portion de l'image qu'il prend en entrée. L'outil retenu dans les réseaux convolutifs est la convo-
lution discrète.
Définition 1-.1 (Convolution discrète) Soient h1,h2 ∈N,K ∈R(2h1+1)×(2h2+1). La convolution
discrète de I par le filtre K est donnée par :
(K∗I)r,s =
h1
∑
u=−h1
h2
∑
v=−h2
Ku,vIr+u,s+v
(.1)
où K est donné par :
K =




K−h1,−h2
...
K−h1,h2
...
K0,0
...
Kh1,−h2
...
Kh1,h2



.
(.2)
La taille du filtre (2h1 +1)×(2h2 +1) précise le champ visuel capturé et traité par K.
Lorsque K parcourt I, le déplacement du filtre est réglé par deux paramètres de stride (horizontal et vertical).
Un stride de 1 horizontal (respectivement vertical) signifie que K se déplace d'une position horizontale
(resp. verticale) à chaque application de .1. Les valeurs de stride peuvent également être supérieures et ainsi
sous-échantillonner I.
Le comportement du filtre sur les bords de I doit également être précisé, par l'intermédiaire d'un paramètre
de padding. Si l'image convoluée (K∗I) doit posséder la même taille que I, alors 2h1 lignes de 0 (h1 en
haut et h1 en bas) et 2h2 colonnes de 0 (h2 à gauche et h2 à droite) doivent être ajoutées. Dans le cas où la
convolution est réalisée sans padding, l'image convoluée est de taille (n1 −2h1)×(n2 −2h2).
2-
DÉFINITION DES COUCHES
Nous introduisons ici les différents types de couches utilisées dans les réseaux convolutifs. L'assemblage de
ces couches permet de construire des architectures complexes pour la classification ou la régression, dont
certaines seront précisées dans un prochain cours.
2.1-
Couche de convolution
Soit l ∈N une couche de convolution. L'entrée de la couche l est composée de n(l−1)cartes provenant de
la couche précédente, de taille n(l−1)
1
×n(l−1)
2
. Dans le cas de la couche d'entrée du réseau (l = 1), l'entrée
est l'image I. La sortie de la couche l est formée de n(l)cartes de taille n(l)
1×n(l)
2. La ie carte de la couche
l, notée Y(l)
i, se calcule comme :
Y(l)
i
= B(l)
i+
n(l−1)
∑
j=1
K(l)
i,j∗Y(l−1)
j
(.3)
où B(l)
i
est une matrice de biais et K(l)
i,jest le filtre de taille (2h(l)
1+1)×(2h(l)
2+1) connectant la je carte de
la couche (l −1) à la iecarte de la couche l (voir la figure 2-2).
n(l)
1et n(l)
2doivent prendre en compte les effets de bords : lors du calcul de la convolution, seuls les pixels
dont la somme est définie avec des indices positifs doivent être traités. Dans le cas où le padding n'est pas
utilisé, les cartes de sortie ont donc une taille de n(l)
1= n(l−1)
1
−2h(l)
1et n(l)
2= n(l−1)
2
−2h(l)
2.

## Page 4

(1,1)
Y (l−1)
i
(1,2)
Y (l−1)
i
(1,3)
Y (l−1)
i
(1,4)
Y (l−1)
i
(1,5)
Y (l−1)
i
(1,6)
Y (l−1)
i
(1,7)
Y (l−1)
i
(1,8)
Y (l−1)
i
(2,1)
Y (l−1)
i
(2,2)
Y (l−1)
i
(2,3)
Y (l−1)
i
(2,4)
Y (l−1)
i
(2,5)
Y (l−1)
i
(2,6)
Y (l−1)
i
(2,7)
Y (l−1)
i
(2,8)
Y (l−1)
i
Y (l−1)
i
(3,2)
Y (l−1)
i
(3,3)
Y (l−1)
i
(3,4)
Y (l−1)
i
(3,5)
Y (l−1)
i
(3,6)
Y (l−1)
i
(3,7)
Y (l−1)
i
(3,8)
Y (l−1)
i
Y (l−1)
i
(4,2)
Y (l−1)
i
(4,3)
Y (l−1)
i
(4,4)
Y (l−1)
i
(4,5)
Y (l−1)
i
(4,6)
Y (l−1)
i
(4,7)
Y (l−1)
i
(4,8)
Y (l−1)
i
Y (l−1)
i
Y (l−1)
i
(5,3)
Y (l−1)
i
(5,4)
Y (l−1)
i
(5,5)
Y (l−1)
i
(5,6)
Y (l−1)
i
(5,7)
Y (l−1)
i
(5,8)
Y (l−1)
i
Y (l−1)
i
Y (l−1)
i
(6,3)
Y (l−1)
i
(6,4)
Y (l−1)
i
(6,5)
Y (l−1)
i
(6,6)
Y (l−1)
i
(6,7)
Y (l−1)
i
(6,8)
Y (l−1)
i
Y (l−1)
i
Y (l−1)
i
Y (l−1)
i
(7,4)
Y (l−1)
i
(7,5)
Y (l−1)
i
(7,6)
Y (l−1)
i
(7,7)
Y (l−1)
i
(7,8)
Y (l−1)
i
Y (l−1)
i
Y (l−1)
i
Y (l−1)
i
(8,4)
Y (l−1)
i
(8,5)
Y (l−1)
i
(8,6)
Y (l−1)
i
(8,7)
Y (l−1)
i
(8,8)
Y (l−1)
i
K−1,−1
K
K−1,0
K
K−1,1
K
K0,−1
K
K0,0
K
K0,1
K
K1,−1
K
K1,0
K
K1,1
K
(1,1)
(1,2)
(1,3)
(1,4)
(1,5)
(1,6)
(2,1)
(2,2)
(2,3)
(2,4)
(2,5)
(2,6)
(3,1)
(3,2)
(3,3)
(3,4)
(3,5)
(3,6)
(4,1)
(4,2)
(4,3)
(4,4)
(4,5)
(4,6)
(5,1)
(5,2)
(5,3)
(5,4)
(5,5)
(5,6)
(6,1)
(6,2)
(6,3)
(6,4)
(6,5)
(6,6)
Y (l)
i
FIGURE 2-1 – Illustration des calculs effectués dans une opération de convolution discrète. Le pixel (2,2)
de l'image Y(l)
i
est une combinaison linéaire des pixels (i, j),i, j ∈[[1,3]] de Y(l−1)
i
, les coefficients de la
combinaison étant portés par le filtre K (équation .3).
Souvent, les filtres utilisés pour calculer Y(l)
i
sont les mêmes, i.e. K(l)
i,j= K(l)
i,kpour j , k. De plus, la somme
dans l'équation (.3) peut être conduite sur un sous ensemble des cartes d'entrée.
Il est possible de mettre en correspondance la couche de convolution et l'opération (.3) qu'elle effectue, avec
un perceptron multicouche. Pour cela, il suffit de réécrire l'équation (.3) : chaque carte Y(l)
i
de la couche l
est formée de n(l)
1·n(l)
2neurones organisés dans un tableau à deux dimensions. Le neurone en position (r,s)
calcule :

Y(l)
i

r,s=

B(l)
i

r,s+
n(l−1)
∑
j=1

K(l)
i,j∗Y(l−1)
j

r,s
(.4)
=

B(l)
i

r,s+
n(l−1)
∑
j=1
h(l)
1
∑
u=−h(l)
1
h(l)
2
∑
v=−h(l)
2

K(l)
i,j

u,v

Y(l−1)
j

r+u,s+v
(.5)
Les paramètres du réseau à entraˆıner (poids) peuvent alors être trouvés dans les filtres K(l)
i,jet les matrices
de biais B(l)
i.
Comme nous le verrons dans la section 2.4-, un sous-échantillonnage est utilisé pour diminuer l'influence
du bruit et des distorsions dans les images. Le sous-échantillonnage peut être également réalisé simplement
avec des paramètres de stride, en sautant un nombre fixe de pixels dans les dimensions horizontale (saut
s(l)
1) et verticale (saut s(l)
2) avant d'appliquer de nouveau le filtre. La taille des images de sortie est alors :
n(l)
1= n(l−1)
1
−2h(l)
1
s(l)
1+1
et
n(l)
2= n(l−1)
2
−2h(l)
2
s(l)
2+1
.
(.6)
Un point clé des réseaux convolutifs est d'exploiter la corrélation spatiale des données. L'utilisation des
noyaux permet d'alléger le modèle, plutôt que d'utiliser des couches complètement connectées.

## Page 5

FIGURE 2-2 – Illustration d'une couche de
convolution l. L'image d'entrée (l = 1) ou
une carte de caractéristiques de la couche
(l −1) est convoluée par différents filtres
pour donner les cartes de sortie de la couche
l.
2.2-
Couche non linéaire
Pour augmenter le pouvoir d'expression des réseaux profonds, on utilise des couches non linéaires. Les
entrées d'une couche non linéaire sont n(l−1)cartes et ses sorties n(l)= n(l−1)cartes Y(l)
i, de taille n(l−1)
1
×
n(l−1)
2
telles que n(l)
1= n(l−1)
1
et n(l)
2= n(l−1)
2
, données par Y(l)
i
= f

Y(l−1)
i

, où f est la fonction d'activation
utilisée dans la couche l. Le tableau .1 propose quelques fonctions d'activation usuelles.
En apprentissage profond, il a été reporté que la sigmo¨ıde et la tangente hyperbolique avaient des perfor-
mances moindres que la fonction d'activation softsign :
Y(l)
i
=
1
1+
Y(l−1)
i
.
(.7)
En effet, les valeurs des pixels des cartes Y(l−1)
i
arrivant près des paliers de saturation de ces fonctions
donnent des gradients faibles, qui ont tendance à s'annuler (problème du gradient évanescent ou vanishing
gradient) lors de la phase d'apprentissage par rétropropagation du gradient. Une autre fonction, non satu-
rante elle, est très largement utilisée. Il s'agit de la fonction ReLU (Rectified Linear Unit) [9] :
Y(l)
i
= max

0,Y(l−1)
i

(.8)
Les neurones utilisant la fonction décrite dans l'équation (.8) sont appelés neurones linéaires rectifiés. Glo-
rot et Bengio [5] ont montré que l'utilisation d'une couche ReLU en tant que couche non linéaire permettait
un entraˆınement efficace de réseaux profonds sans pré-entraˆınement non supervisé. Plusieurs variantes de
cette fonction existent, par exemple pour assurer une différentiabilité en 0 ou pour proposer des valeurs
non nulles pour des valeurs négatives de l'argument. La figure 2-3. illustre quelques unes de ces fonctions
d'activation.
2.3-
Couches de normalisation
La normalisation prend aujourd'hui une place de plus en plus importante, notamment depuis les travaux
de Ioffe et Szegedy [8]. Les auteurs suggèrent qu'un changement dans la distribution des activations d'un
réseau profond, résultant de la présentation d'un nouveau mini batch d'exemples, ralentit le processus d'ap-
prentissage. Pour pallier ce problème, chaque activation du mini batch est centrée et normée (variance
unité), la moyenne et la variance étant calculées sur le mini batch entier, indépendamment pour chaque
activation. Des paramètres d'offset β et multiplicatif γ sont alors appliqués pour normaliser les données
d'entrée (algorithme 1).
Lorsque la descente de gradient est achevée, un post apprentissage est appliqué dans lequel la moyenne et
la variance sont calculées sur l'ensemble d'entraˆınement et remplacent µB et σ2
B(algorithme 2).

## Page 6

Rampe
f(x) = x
f′(x) = 1
Heaviside
f(x) =
(
0
si x < 0
1
si x ≥0
f′(x) =
(
0
si x , 0
?
si x = 0
Logistique ou
sigmo¨ıde
f(x) =
1
1+e−x
f′(x) = f(x)

1 −f(x)

Tangente
hyperbolique
f(x) = tanh(x)
=
2
1+e−2x −1
f′(x) = 1 −f2(x)
Arc Tangente
f(x) = tan−1(x)
f′(x) =
1
x2+1
ReLU
f(x) =
(
0
si x < 0
x
si x ≥0
f′(x) =
(
0
si x , 0
1
si x = 0
Exponentielle
Linéaire
f(x) =
(
α(ex−1)
si x < 0
x
si x ≥0
f′(x) =
(
f(x) + α
si x < 0
1
si x ≥0
TABLE .1 – Quelques fonctions d'activation
2.4-
Couche d'agrégation et de sous-échantillonnage
Le sous-échantillonnage (pooling) des cartes obtenues par les couches précédentes a pour objectif d'assurer
une robustesse au bruit et aux distorsions.
La sortie d'une couche d'agrégation l (figure 2-4) est composée de n(l)= n(l−1)cartes de taille réduite.
En général, l'agrégation est effectuée en déplac¸ant dans les cartes d'entrée une fenêtre de taille 2p × 2p
toutes les q positions (il y a recouvrement si q < p et non recouvrement sinon), et en calculant, pour chaque
position de la fenêtre, une seule valeur, affectée à la position centrale dans la carte de sortie. On distingue
généralement deux types d'agrégation :

## Page 7

−4
−2
2
4
2
−1
1
2
3
4
5
2
ReLU(x) = max(0,x)
LeakyReLU(x,α) =
(
x
si x > 0
αx
sinon
−4
−2
2
4
2
4
−4
−2
2
4
2
4
elu(x,α) =
(
x
si x > 0
α(ex−1)
sinon
SeLU(x,α,λ) =
(
λx
si x > 0
λα(ex−1)
sinon
FIGURE 2-3 – Quelques fonctions d'activation
Algorithme 1 : Normalisation par batch sur la présentation d'un mini batch B
Données : valeurs de l'activation x sur un mini batch B = {x1 ···xm}
Paramètres β,γ à apprendre
Résultat : Données normalisées {y1 ···ym} = BNγ,β(x1 ···xm)
début
µB =1
m
m
∑
i=1
xi
σ2
B= 1
m
m
∑
i=1
(xi −µB)2
pour i=1 à m faire
yi = γxi−µB
q
σ2
B+ε +β
La moyenne : on utilise un filtre KB de taille (2h1 +1)×(2h2 +1) défini par :
(KB)r,s =
1
(2h1 +1)(2h2 +1)

## Page 8

Nn = N
pour i=1 à K faire
Calculer yi= BNγ,β(xi) à l'aide de l'algorithme 1
Modifier chaque couche de Nn : l'entrée yiremplace l'entrée xi
Entraˆıner Nn pour optimiser les paramètres de N et (γi,βi)1≤i≤K
Nf= Nn
pour i=1 à K faire
Utiliser Nfsur des batchs B de taille m
Calculer la moyenne des moyennes ¯xiet des variances Var(xi)
Remplacer dans Nfla transformation yi= BNγ,β(xi) par
yi=
γi
p
Var(xi)+ε
xi+
βi−
γi ¯xi
p
Var(xi)+ε
!
FIGURE 2-4
–
Couche
d'agrégation
et
de
sous-
échantillonnage l. Chacune des n(l−1)cartes de la
couche l −1 est traitée individuellement. Chaque neurone
des n(l)= n(l−1)cartes de sortie est la moyenne (ou
le maximum) des valeurs contenues dans une fenêtre
de taille donnée dans la carte correspondante de la
couche (l −1).
Le maximum : la valeur maximum dans la fenêtre est retenue.
Le maximum est souvent utilisé pour assurer une convergence rapide durant la phase d'entraˆınement.
L'agrégation avec recouvrement, elle, semble assurer une réduction du phénomène de surapprentissage
2.5-
Couche complètement connectée
Si l et (l −1) sont des couches complètement connectées, l'équation :
z(l)
i
=
m(l−1)
∑
k=0
w(l)
i,ky(l−1)
k
ou
Z(l)= W(l)Y(l−1)
(.9)
avec Z(l), W(l)et Y(l−1)les représentations vectorielle et matricielle des entrées z(l)
i, des poids w(l)
i,ket des
sorties y(l−1)
k
, permet de relier ces deux couches.
Dans le cas contraire, la couche l attend n(l−1)entrées de taille n(l−1)
1
×n(l−1)
2
et le ieneurone de la couche

## Page 9

où w(l)
i,j,r,sest le poids connectant le neurone en position (r,s) de la je carte de la couche (l −1) au ie neurone
de la couche l.
En pratique, les réseaux convolutifs sont utilisés pour apprendre une hiérarchie dans les données et la
(ou les) couche(s) complètement connectée(s) est(sont) utilisée(s) en bout de réseau pour des tâches de
classification ou de régression.
Une couche de classification classiquement mise en œuvre utilise le classifieur softmax, qui généralise la
régression logistique au cas multiclasse (k classes). L'ensemble d'apprentissage Ea =
n
(x(i),y(i)),i ∈[[1···m]]
o
est donc tel que y(i)∈[[1···k]] et le classifieur estime la probabilité P(y(i)= j|x(i)) pour chaque classe
1 ≤j ≤k. Le classifieur softmax calcule cette probabilité selon :
∀j ∈[[1···k]]
P(y(i)= j|x(i),W) =
eW⊤
jx(i)
k
∑
l=1
eW⊤
lx(i)
(.11)
où W est la matrice des paramètres du modèle (les poids). Ces paramètres sont obtenus en minimisant une
fonction de coût, qui peut par exemple s'écrire :
J(W) = −1
m
m
∑
i=1
k
∑
j=1
Iy(i)=jlog






eW⊤
jx(i)
k
∑
l=1
eW⊤
lx(i)






+λ
2
n
∑
i=1
k
∑
j=1
W2
ji
(.12)
où λ est un paramètre de régularisation contrôlant le second terme du coût qui pénalise les grandes valeurs
des poids (régularisation ℓ2).
3-
RÉGULARISATION
Un des enjeux principaux en apprentissage automatique est de construire des algorithmes ayant une bonne
capacité de généralisation. Les stratégies mises en œuvre pour arriver à cette fin rentrent dans la catégorie
générale de la régularisation et de nombreuses méthodes sont aujourd'hui proposées en ce sens. Nous
faisons ici un focus sur trois stratégies largement utilisées en apprentissage profond.
3.1-
Régularisation de la fonction de coût
L'équation .12 est un exemple de régularisation de la fonction de coût, utilisée lors de la phase d'en-
traˆınement. À la fonction d'erreur est ajoutée une fonction des poids du réseau, qui peut prendre de multiples
formes. Les deux principales stratégies sont :
— La régularisation ℓ2 (ou ridge regression), qui force les poids à avoir une faible valeur absolue : un
terme de régularisation fonction de la norme ℓ2 de la matrice des poids est ajouté (à la manière de
l'équation .12). On parle souvent de weight decay.
— La régularisation ℓ1, qui tend à rendre épars le réseau profond, i.e. à imposer à un maximum de
poids de s'annuler. Un terme de régularisation, somme pondérée des valeurs absolues des poids, est
ajouté à la fonction objectif.

## Page 10

Les techniques de dropout se rapprochent des stratégies classiques de bagging en apprentissage automa-
tique. L'objectif est d'entraˆıner un ensemble constitué de tous les sous-réseaux qui peuvent être construits
en supprimant des neurones (hors neurones d'entrée et de sortie) du réseau initial. Si le réseau comporte |W|
neurones cachés, il existe ainsi 2|W|modèles possibles. En pratique, les neurones cachés se voient perturbés
par un bruit binomial, qui a pour effet de les empêcher de fonctionner en groupe et de les rendre, au contraire,
plus indépendants. Le phénomène de surapprentissage est ainsi fortement réduit sur le réseau, qui doit
décomposer les entrées en caractéristiques pertinentes, indépendamment les unes des autres. Les réseaux
construits par dropout partagent partiellement leurs paramètres, ce qui diminue l'empreinte mémoire de la
méthode.
Lors de la phase de prédiction, le réseau complet est utilisé, mais les neurones cachés sont pondérés par
la fraction de bruit utilisé pendant l'apprentissage (i.e. pour chaque neurone le nombre de fois où il a été
supprimé d'un sous-réseau, rapporté au nombre total de réseaux), afin de conserver la valeur moyenne des
activations des neurones identiques à celles durant l'apprentissage.
Notons qu'il est également possible d'éteindre non pas un neurone, mais un poids. La stratégie correspon-
dante est appelée DropConnect.
3.3-
Partage de paramètres
La régularisation de la fonction de coût permet d'imposer aux poids certaines contraintes (par exemple
de rester faibles en amplitude pour la régularisation ℓ2, ou de s'annuler pour la régularisation ℓ1). Il peut
également être intéressant d'imposer certains a priori sur les poids, par exemple une dépendance entre les
valeurs des paramètres.
Une dépendance classique consiste à imposer que les valeurs de certains poids soient proches les unes des
autres (dans le cas par exemple où deux modèles de classification M1 et M2, de paramètres W1 et W2,
opèrent sur des données similaires et sur des classes identiques) et, là encore, une stratégie de pénalisation
de la fonction objectif peut être utilisée. Cependant, il est plus courant dans ce cas d'imposer que les
paramètres soient égaux (dans l'exemple précédent imposer W1 = W2) et d'arriver à une stratégie dite de
partage des paramètres. Dans le cas des réseaux convolutifs utilisés en vision, cette régularisation est assez
intuitive puisque les entrées (images) possèdent de nombreuses propriétés invariantes par transformations
affines (une image de voiture reste une image de voiture, même si l'image est translatée ou mise à l'échelle,
cf. figure 3-5). Le réseau exploite alors ce partage de paramètres, en calculant une même caractéristique
(un neurone et son poids) à différentes positions dans l'image. De ce fait, le nombre de paramètres est
drastiquement réduit, ainsi que l'empreinte mémoire du réseau appris.
image
neurones
x0
x1
x2
FIGURE 3-5 – Partage de paramètres : les neurones voient
des champs réceptifs distincts, mais partagent les mêmes pa-
ramètres (poids). Leur capacité de détection d'un triangle
restera la même, quelle que soit la position de l'objet dans
l'image.
4-
INITIALISATION
Une initialisation convenable des poids est essentielle pour assurer une convergence de la phase d'en-
traˆınement. Un choix arbitraire des poids (à zéro, à de petites ou grandes valeurs aléatoires) peut ralentir,
voire causer de la redondance dans le réseau (problème de la symétrie).

## Page 11

4.1-
Initialisation prenant en compte les variations des neurones
Pour illustrer le propos, on suppose que l'entrée du réseau de neurones est composée de n(1)entrées x =
(x1 ...xn(1))⊤, les xi étant i.i.d, normalisés selon une loi N (0,σx). Pour simplifier la démonstration, on
suppose que la couche suivante calcule un simple potentiel post synaptique : pour un neurone de cette
couche, ce potentiel est w⊤x, avec w ∈Rn(1)i.i.d N (0,σw). La variance de ce potentiel est alors
Var(w⊤x) =
n(1)
∑
i=1
Var(wixi) =
n(1)
∑
i=1

E(wi)2Var(xi)+E(xi)2Var(wi)+Var(wi)Var(xi)

Les entrées et les poids sont de moyenne nulle, donc
Var(w⊤x) =
n(1)
∑
i=1
σxσw
et puisque les wixi sont i.i.d.
Var(w⊤x) = n(1)σxσw
On montre plus généralement que sur la lecouche cachée, la variance de Y(l)est
Var(Y(l)) =

n(l)Var(wi)
l
Var(xi)
Chaque neurone peut donc varier dans un rapport de n(l)fois la variation de son entrée (qui est elle même
n(l−1)fois la variance de son entrée...)
On a alors les cas de figure suivants :
— si n(l)Var(wi) > 1 le gradient va tendre vers de grandes valeurs à mesure que l'on s'enfonce dans le
réseau (que l croˆıt)
— si n(l)Var(wi) < 1 le gradient disparaˆıt à mesure que l'on s'enfonce dans le réseau
Pour éviter ces deux problèmes, la solution est de forcer n(l)Var(wi) = 1, soit Var(wi) = 1/n(l). On initialise
donc les poids se la couche l selon une loi
1
√
n(l−1) N (0,1)
Cette procédure est la méthode d'initialisation de Xavier, ou de Glorot [4].
4.2-
Initialisation de He
He a montré dans [7] que la méthode de Xavier pouvait ne pas fonctionner correctement lorsque les traite-
ments non linéaires étaient effectués par la fonction ReLU. Les auteurs proposent alors de plutôt multiplier
par
√
2
√
n(l−1) pour prendre en compte la partie négative qui ne participe pas au calcul de la variance.
5-
APPRENTISSAGE
La présence de nombreuses couches cachées va permettre de calculer des caractéristiques beaucoup plus
complexes et informatives des entrées. Chaque couche calculant une transformation non linéaire de la
couche précédente, le pouvoir de représentation de ces réseaux s'en trouve amélioré. On peut par exemple
montrer qu'il existe des fonctions qu'un réseau à k couches peut représenter de manière compacte (avec un
nombre de neurones cachés qui est polynomial en le nombre des entrées), alors qu'un réseau à k−1 couches
ne peut pas le faire, à moins d'avoir une combinatoire exponentielle sur le nombre de neurones cachés.

## Page 12

Si l'intérêt de ces réseaux est manifeste, la complexité de leur utilisation vient de l'étape d'apprentissage.
Jusqu'à récemment, l'algorithme utilisé était classique et consistait en une initialisation aléatoire des poids
du réseau, suivie d'un entraˆınement sur un ensemble d'apprentissage, en minimisant une fonction objectif.
Cependant, dans le cas des réseaux profonds, cette approche peut ne pas être adaptée :
— Les données étiquetées doivent être en nombre suffisant pour permettre un entraˆınement efficace,
d'autant plus que le réseau est complexe. Dans le cas contraire, un surapprentissage peut notamment
être induit.
— Sur un tel réseau, l'apprentissage se résume à l'optimisation d'une fonction fortement non convexe,
qui amène presque sûrement à des minima locaux lorsque des algorithmes classiques sont utilisés.
— Dans l'étape de rétropropagation, les gradients diminuent rapidement à mesure que le nombre de
couches cachées augmente. La dérivée de la fonction objectif par rapport à W devient alors très
faible à mesure que le calcul se rétropropage vers la couche d'entrée. Les poids des premières
couches changent donc très lentement et le réseau n'est plus en capacité d'apprendre. Ce problème
est connu sous le nom de problème de gradient évanescent (vanishing gradient).
L'algorithme principalement utilisé pour l'apprentissage des réseaux convolutifs reste la rétropropagation
du gradient. Le choix de la fonction objectif, de sa régularisation, de la méthode d'optimisation (descente
de gradient, méthodes à taux d'apprentissage adaptatifs telles qu'AdaGrad, RMSProp ou Adam) et des
paramètres associés, ou des techniques de présentation des exemples (batchs, minibatchs) sont autant de
facteurs importants permettant aux modèles non seulement de converger vers un optimum local satisfaisant,
mais également de proposer un modèle final ayant une bonne capacité de généralisation.
Aujourd'hui, de nombreux réseaux, déjà entraˆınés, sont mis à disposition. En effet, ces entraˆınements
nécessitent de grandes bases d'apprentissage (type ImageNet) et une puissance de calcul assez élevée (GPU
obligatoire(s)). Pour le traitement de problèmes précis, des méthodes existent, qui partent de ces réseaux
préentraˆınés et les modifient localement pour, par exemple, apprendre de nouvelles classes d'images non en-
core vues par le réseau. L'idée sous-jacente est que les premières couches capturent des caractéristiques bas
niveau et que la sémantique vient avec les couches profondes. Ainsi, dans un problème de classification, où
les classes n'ont pas été apprises, on peut supposer qu'en conservant les premières couches on extraira des
caractéristiques communes des images (bords, colorimétrie,...) et qu'en changeant les dernières couches (in-
formation sémantique et haut niveau et étage de classification), c'est-à-dire en réapprenant les connexions,
on spécifiera le nouveau réseau pour la nouvelle tâche de classification. Cette approche rentre dans le cadre
des méthodes de transfer learning [10] et de fine tuning, cas particulier d'adaptation de domaine :
— Les méthodes de transfert prennent un réseau déjà entraˆıné, enlèvent la dernière couche complètement
connectée et traitent le réseau restant comme un extracteur de caractéristiques. Un nouveau classi-
fieur, la dernière couche, est alors entraˆıné sur le nouveau problème.
— Les méthodes de fine tuning ré-entraˆınent le classifieur du réseau et remettent à jour les poids du
réseau pré-entraˆıné par rétropropagation.
Plusieurs facteurs influent sur le choix de la méthode à utiliser : la taille des données d'apprentissage du
nouveau problème et la ressemblance du nouveau jeu de données avec celui qui a servi à entraˆıner le réseau
initial :
— Pour un jeu de données similaire de petite taille, on utilise du transfer learning, avec un classifieur
utilisé sur les caractéristiques calculées sur les dernières couches du réseau initial.
— Pour un jeu de données de petite taille et un problème différent, on utilise du transfer learning, avec
un classifieur utilisé sur les caractéristiques calculées sur les premières couches du réseau initial.
— Pour un jeu de données, similaire ou non, de grande taille, on utilise le fine tuning.
Notons qu'il est toujours possible d'augmenter la taille du jeu de données par des technique d'augmentation
de données.
Dans le cas où un réseau ad hoc doit être construit et où une base d'apprentissage suffisante est disponible,
l'entraˆınement par optimisation reste possible. Il existe en particulier des techniques d'apprentissage couche
à couche, lorsque les couches successives calculent des fonctions d'activation des couches précédentes
(empilement d'autoencodeurs par exemple).

## Page 13

L'idée est d'entraˆıner les couches une à une, d'abord dans un réseau à une couche cachée, puis à deux
couches cachées... À chaque étape k, la couche k est ajoutée et a pour entrée la couche k−1 précédemment
entraˆınée. L'entraˆınement peut être supervisé, mais le plus souvent il est non supervisé. Les poids issus de
cet entraˆınement servent d'initialisation pour le réseau final.
En comparaison des points précédents, cette approche est bien plus pertinente :
— Les données non étiquetées sont très faciles à obtenir.
— L'initialisation des poids sur des données non étiquetées est plus performante qu'une initialisation
aléatoire. Empiriquement, une méthode type descente de gradient permet d'aboutir à un meilleur
minimum local (les données non étiquetées fournissent en effet des informations a priori déjà im-
portantes sur les données).
5.3-
Visualisation du mécanisme des réseaux convolutifs
Le mécanisme interne des réseaux convolutifs est mal compris et l'analyse des raisons qui font que leur
puissance de prédiction est importante n'est pas aisée. S'il est toujours possible de rétroprojeter les acti-
vations depuis la première couche de convolution, les couches d'agrégation et de rectification empêchent
de comprendre le fonctionnement des couches suivantes, ce qui peut être gênant dans la construction et
l'amélioration de ces réseaux.
Les méthodes de visualisation du fonctionnement des réseaux convolutifs peuvent être rangées en trois
catégories, décrites dans les paragraphes suivants.
5.4-
Méthodes de visualisation de base
Les méthodes les plus simples consistent à visualiser les activations lors du passage d'une image dans le
réseau. Pour des activations type ReLU, ces activations sont ininterprétables au début de l'entraˆınement,
mais à mesure que ce dernier progresse, les cartes d'activation Y(l)
i
deviennent localisées et éparses.
Il est également possible de visualiser les filtres des différentes couches de convolution (figure 5-6). Les
filtres des premières couches agissent comme des détecteurs de bords et coins et, à mesure que l'on s'en-
fonce dans le réseau, les filtres capturent des concepts haut niveau comme des objets ou encore des visages.
Citons encore d'autres méthodes qui proposent de visualiser les dernières couches (les couches complètement
connectées) de grande dimension (par exemple 4096 pour AlexNet) via une méthode de réduction de di-
mension.
FIGURE 5-6 – Visualisation des filtres de la première couche d'AlexNet (à gauche, 64 filtres 11×11) et de
ResNet-18 (à droite, 64 filtres 7×7).

## Page 14

Plusieurs stratégies peuvent être adoptées pour sonder le fonctionnement d'un réseau convolutif, en utilisant
les informations portées par les cartes Y(l)
i, parmi lesquelles :
— Utiliser des couches de convolution transposée (improprement appelées parfois couches de déconvolution),
ajoutées à chaque couche de convolution du réseau. Étant données les cartes d'entrée de la couche l,
les cartes de sortie Y(l)
i
sont envoyées dans la couche de convolution transposée correspondante au
niveau l. Cette dernière reconstruit les Y(l−1)
i
qui ont permis le calcul des activations de la couche l.
Le processus est alors itéré jusqu'à atteindre la couche d'entrée l = 1, les activations de la couche l
étant alors rétroprojetées dans le plan image [13]. La présence de couches d'agrégation et de rectifi-
cation rend ce processus non inversible (par exemple, une couche d'agrégation maximum nécessite
de connaˆıtre à quelles positions de l'image Y(l)
i
sont situés les maxima retenus).
— Faire passer un grand nombre d'images dans le réseau et, pour un neurone particulier, conserver
celle qui a le plus activé ce neurone. Il est alors possible de visualiser les images pour comprendre
ce à quoi le neurone s'intéresse dans son champ réceptif (figure 5-7).
FIGURE 5-7 – Champ récéptif de quelques neurones de la dernière couche d'agrégation du réseau AlexNet,
superposées aux images ayant le plus fortement activé ces neurones. Le champ est encadré en blanc, et la
valeur d'activation correspondante est reportée en haut. On voit par exemple que certains neurones sont très
sensibles aux textes, d'autres aux réflexions spéculaires, ou encore aux hauts du corps (source : [3]).
— Cacher (par un rectangle noir par exemple) différentes parties de l'image d'entrée qui est d'une
certaine classe (disons un chien) et observer la sortie du réseau (la probabilité de la classe de l'image
d'entrée). En représentant les valeurs de probabilité de la classe d'intérêt comme une fonction de
la position du rectangle occultant, il est possible de voir si le réseau s'intéresse effectivement aux
parties de l'image spécifiques de la classe, ou à des autres zones (le fond par exemple) (figure 5-8).
5.6-
Méthodes fondées sur le gradient
Pour comprendre quelle(s) partie(s) de l'image est (sont) utilisée(s) par le réseau pour effectuer une prédiction,
il est possible de calculer des cartes de saillance (saliency maps). L'idée est relativement simple : calculer le
gradient de la classe de sortie par rapport à l'image d'entrée. Cela indique à quel point une petite variation
dans l'image induit un changement de prédiction. En visualisant les gradients, on observe alors par exemple
leurs fortes valeurs, indiquant qu'une petite variation du pixel correspondant augmente la valeur de sortie.
Il est également possible d'utiliser le gradient par rapport à la dernière couche de convolution (approche
Grad-CAM), ce qui permet de récupérer des informations de localisation spatiale des régions importantes
pour la prédiction (figure 5-9, droite).
Plus généralement, en choisissant un neurone intermédiaire du réseau (d'une couche de convolution), la
méthode de rétropropagation guidée calcule le gradient de sa valeur par rapport aux pixels de l'image

## Page 15

FIGURE 5-8 – Occlusion d'une image (à gauche). Le rectangle noir est déplacé dans l'image et pour chaque
position la probabilité de la classe de l'image (ici un loulou de Poméranie) est enregistrée. Ces probabilités
sont ensuite représentées sous forme d'une carte 2D (à droite). La probabilité de la classe s'effondre lorsque
le rectangle couvre une partie de la face du chien. Cela suggère que cette face est grandement responsable
de la forte probabilité de classement de l'image comme un loulou. A l'inverse, l'occlusion du fond n'altère
pas la forte valeur de probabilité de la classe (source : [13]).
d'entrée, ce qui permet de souligner les parties de l'image auxquelles ce neurone répond (figure 5-9, mi-
lieu).
FIGURE 5-9 – Approches par gradient de visualisation du fonctionnement d'un réseau convolutif. Compa-
raison de la méthode de rétropropagation guidée et de Grad-CAM.(source : [11]).
Ces gradients peuvent également être utilisés dans la méthode de montée de gradient (gradient Ascent),
dont l'objectif est de générer une image qui active de manière maximale un neurone donné du réseau. Le
principe est d'itérativement passer l'image d'entrée I dans le réseau pour obtenir les valeurs des cartes Y(l)
i,
de rétropropager pour obtenir le gradient d'un neurone par rapport aux pixels de I et d'opérer une petite
modification de ces pixels. Outre son aspect informatif sur la structure interne du réseau étudié (visualisation

## Page 16

FIGURE 5-10 – Visualisation des 4 premières couches de convolution d'un réseau convolutif par montée de
gradient (source : [12]).
6-
QUELQUES APPLICATIONS
Depuis leur introduction en reconnaissance de caractères manuscrits [1], les réseaux convolutifs n'ont cessé
de trouver des champs applicatifs, commerciaux et parfois ludiques. Parmi ces applications, nous en citons
ici quelques-unes.
6.0.0-.1
La classification d'images
Premier domaine d'application des réseaux convolutifs, la classification d'images consiste à affecter une
image à une classe, apprise par le réseau sur un grand nombre d'exemples. Depuis l'avènement d'ImageNet,
et la mise en place de la compétition ILSVRC, les résultats obtenus ne cessent de s'améliorer et sont depuis
quelques années la référence dans ce domaine (dépassant même les performances humaines en 2015).
6.0.0-.2
L'annotation de scènes
Des réseaux convolutifs ont été utilisés pour annoter des scènes 2D ou 2D+t, i.e. assigner à chaque pixel un
label identifiant l'objet auquel il appartient. De nombreux réseaux ont été développés à cet effet (R-CNN,
Fast R-CNN, Mast R-CNN par exemple) (figure 6-11(a)).
6.0.0-.3
La reconnaissance d'actions
Le développement de champs réceptifs 3D dans les réseaux convolutifs a permis d'extraire dans ces réseaux
des caractéristiques invariantes à la translation. L'intégration de techniques de régularisation adaptée (type
partage de paramètres) a rendu possible l'optimisation de ces réseaux pour la reconnaissance d'actions dans
des scènes dynamiques.
6.0.0-.4
L'analyse de documents
L'analyse de documents à des fins de reconnaissance de caractères, de classification de documents ou encore
d'annotation sémantique a largement bénéficié de l'apport des réseaux convolutifs.
6.0.0-.5
L'augmentation de données
De nombreux réseaux ont été proposés pour ajouter à des données nD des informations manquantes (colo-
risation d'images, figure 6-11(b), inpainting, restauration d'images, superrésolution), ou pour proposer des

## Page 17

(a) Annotation sémantique (source [6]).
(b) Colorisation d'images (source [14])
(c) transfert de style (source [2])
FIGURE 6-11 – Quelques applications des réseaux convolutifs.
versions différentes des données initiales en fonction d'une contrainte de style extérieure (transfert de style,
figure 6-11(c)).
Les réseaux convolutifs sont des réseaux spécialisés pour traiter des données dont la topologie se conforme
à une structure de grille n-dimensionnelle. Dans le cas de données 1D séquentielles, d'autres réseaux per-
formants ont été développés : les réseaux récurrents.
7-
PARTIE PRATIQUE
A l'aide du notebook fourni, réalisez le réseau convolutif de la figure 7-12.
La fonction de perte utilisée est l'entropie croisée et l'algorithme d'optimisation ADAM.

## Page 19

[1] Y. Le Cun, B. Boser, J. S. Denker, R. E. Howard, W. Habbard, L. D. Jackel, and D. Henderson.
Advances in neural information processing systems 2. chapter Handwritten Digit Recognition with a
Back-propagation Network, pages 396–404. Morgan Kaufmann Publishers Inc., San Francisco, CA,
USA, 1990.
[2] L.A. Gatys, A.S. Ecker, and M. Bethge. A neural algorithm of artistic style. CoRR, abs/1508.06576,
2015.
[3] R. Girshick, J. Donahue, T. Darrell, and J. Malik. Rich feature hierarchies for accurate object detection
and semantic segmentation. In 2014 IEEE Conference on Computer Vision and Pattern Recognition
(CVPR), volume 00, pages 580–587, June 2014.
[4] Xavier Glorot and Yoshua Bengio. Understanding the difficulty of training deep feedforward neural
networks. In In Proceedings of the International Conference on Artificial Intelligence and Statistics
(AISTATS'10). Society for Artificial Intelligence and Statistics, 2010.
[5] Xavier Glorot, Antoine Bordes, and Yoshua Bengio. Deep sparse rectifier neural networks. In Geof-
frey J. Gordon, David B. Dunson, and Miroslav Dud ˜Ak, editors, AISTATS, volume 15 of JMLR
Proceedings, pages 315–323. JMLR.org, 2011.
[6] K. He, G. Gkioxari, P. Dollár, and R. B. Girshick. Mask R-CNN. CoRR, abs/1703.06870, 2017.
[7] Kaiming He, Xiangyu Zhang, Shaoqing Ren, and Jian Sun. Deep residual learning for image recog-
nition. CoRR, abs/1512.03385, 2015.
[8] Sergey Ioffe and Christian Szegedy. Batch normalization : Accelerating deep network training by
reducing internal covariate shift. In Francis R. Bach and David M. Blei, editors, ICML, volume 37 of
JMLR Workshop and Conference Proceedings, pages 448–456. JMLR.org, 2015.
[9] Vinod Nair and Geoffrey E. Hinton. Rectified linear units improve restricted boltzmann machines. In
Johannes F ˜A¼rnkranz and Thorsten Joachims, editors, ICML, pages 807–814. Omnipress, 2010.
[10] Sinno Jialin Pan and Qiang Yang. A survey on transfer learning. IEEE Trans. on Knowl. and Data
Eng., 22(10) :1345–1359, October 2010.
[11] Ramprasaath R. Selvaraju, Michael Cogswell, Abhishek Das, Ramakrishna Vedantam, Devi Parikh,
and Dhruv Batra. Grad-cam : Visual explanations from deep networks via gradient-based localization.
In ICCV, pages 618–626. IEEE Computer Society, 2017.
[12] Jason Yosinski, Jeff Clune, Anh Mai Nguyen, Thomas J. Fuchs, and Hod Lipson. Understanding
neural networks through deep visualization. CoRR, abs/1506.06579, 2015.
[13] Matthew D. Zeiler and Rob Fergus. Visualizing and understanding convolutional networks. CoRR,
abs/1311.2901, 2013.
[14] Han Zhang, Tao Xu, Hongsheng Li, Shaoting Zhang, Xiaolei Huang, Xiaogang Wang, and Dimi-
tris N. Metaxas. Stackgan : Text to photo-realistic image synthesis with stacked generative adversarial
networks. CoRR, abs/1612.03242, 2016.