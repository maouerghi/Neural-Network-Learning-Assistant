---
source: ../data/raw/theory/Auto Encoder.pdf
ext: .pdf
pages: 9
---

# Auto Encoder

## Page 2

h
Decodeur
Encodeur
x
ˆx
f ou pencodeur(h|.)
g ou pdecodeur(.|h)
FIGURE 1-1 – Architecture générale d'un autoencodeur
2-
INFLUENCE DE LA TAILLE DE L'ESPACE DE CO-
DAGE
2.1-
Le cas |H | < |X |
Lorsque la dimension du code h est inférieure à celle de x, l'encodeur E apprend à réduire la dimension. Le
décodeur, une fois appris, permet de créer une donnée dans X à partir d'un point de H : il agit donc comme
un modèle génératif.
L'apprentissage (la recherche des valeurs de wE et wD) s'effectue par minimisation d'une fonction de perte
ℓ(x,g

f(x;wE);wD)

Si g est linéaire et ℓest la fonction de perte quadratique, alors l'autoencodeur agit comme l'analyse en
composantes principales. Dans le cas plus général, l'autoencodeur apprend une représentation plus com-
plexe des données. Il faut cependant prendre garde à ce que f et g ne soient pas trop complexes, auquel cas
l'autoencodeur ne saura faire que copier exactement l'entrée, sans extraire dans H d'information utile sur
les données.
L'espace H peut être utilisé pour de la visualisation en dimension réduite des données, pour des tâches de
classification, ou plus simplement pour un espace de représentation plus compact des données de X (figure
2-2).
2.2-
Le cas |H | ≥|X |
Si la taille de l'espace de représentation H est supérieure à celle de l'espace d'entrée, on comprend assez
facilement qu'il est très aisé pour l'autoencodeur d'apprendre l'identité, sans extraire d'information utile
des données initiales (il suffit de propager X dans H ). Il est donc nécessaire de contraindre le modèle.
3-
AUTOENCODEURS RÉGULARISÉS
Régulariser un autoencodeur permet d'entraˆıner efficacement l'algorithme, en choisissant de plus la dimen-
sion de H et la complexité de f et g en fonction de la complexité de la distribution à modéliser. Plutôt que

## Page 3

FIGURE 2-2 – Utilisation d'un autoencodeur pour la compression et la génération de chiffres manuscrits.
Les images MNIST (28×28, ligne du haut) sont encodées par un simple perceptron multicouche à activation
sigmo¨ıde et une seule couche cachée de taille 36. Le code est visualisé (ligne du milieu) sous la forme
d'images 6×6. Le décodeur produit des images reconstruites (ligne du bas) à partir de ce code.
de limiter la capacité du modèle (en imposant par exemple que E et D soient des réseaux multicouches à
faible profondeur et/ou que H soit de faible dimension), la régularisation construit une fonction de perte qui
encourage l'autoencodeur à avoir des propriétés supplémentaires, en plus de celle de reproduire son entrée.
Un autoencodeur régularisé minimise la fonction
ℓ(x,g

f(x;wE);wD)

+βΩ(h)
où Ω(h) est un terme de pénalisation permettant de contraindre les paramètres du modèle et β ∈R contrôle
le poids du terme de pénalité dans l'optimisation.
3.1-
Autoencodeurs parcimonieux
Les autoencodeurs parcimonieux (ou épars) sont typiquement utilisés pour apprendre des caractéristiques
pertinentes des données d'entrée, qui sont ensuite utilisées comme entrées d'algorithmes de classification
ou de régression.
Supposons que E et D soient des perceptrons multicouches. Il est alors par exemple possible d'imposer aux
neurones d'être "inactifs" la plupart du temps, en définissant l'inactivité comme une valeur de sortie du
neurone proche de zéro (pour une sigmo¨ıde, ou -1 pour une tangente hyperbolique). Pour cela, on dispose
de m exemples S = {x1 ···xm}. On note y(l)
j(x) l'activation du neurone caché j de la couche l lorsque
l'entrée x est présentée au réseau. On note également
ˆρj =1
m
m
∑
i=1
h
y(l)
j(xi)
i
l'activation moyenne du neurone caché j sur présentation de S. L'objectif est alors d'imposer ˆρj = ρ, où
ρ est une valeur proche de zéro (ainsi l'activation moyenne de chaque neurone caché doit être faible), par
l'intermédiaire d'une définition adaptée de Ω. De nombreux choix sont possibles. Par exemple pour un
réseau à une couche cachée :
Ω(h) =
n(2)
∑
j=1
ρlogρ
ˆρj
+(1−ρ)log 1−ρ
1−ˆρj
=
n(2)
∑
j=1
KL(ρ||ˆρj),
où KL(ρ||ˆρ j) est la divergence de Kullback-Leibler (KL) entre une variable aléatoire de loi de Bernoulli de
moyenne ρ et une variable aléatoire de loi de Bernoulli de moyenne ˆρj.
On peut alors montrer que KL(ρ||ˆρj) = 0 si ˆρj = ρ, et KL croˆıt de fac¸on monotone lorsque ˆρ j s'éloigne de ρ.
Le calcul des dérivées partielles et la descente de gradient changent peu pour l'algorithme d'optimisation.
Il faut cependant connaˆıtre au préalable les ˆρj et donc faire dans un premier temps une propagation avant
sur tous les exemples de S permettant de calculer les activations moyennes.

## Page 4

Dans le cas où la base d'apprentissage est suffisamment petite, elle tient entièrement en mémoire et les
activations peuvent être stockées pour calculer ˆρj. Les activations stockées peuvent alors être utilisées dans
l'étape de rétropropagation sur l'ensemble des exemples.
Dans le cas contraire, le calcul de ˆρj peut être fait en accumulant les activations calculées exemple par
exemple, mais sans sauvegarder les valeurs de ces activations. Une seconde propagation sur chaque exemple
sera alors nécessaire pour permettre la rétropropagation.
Les autoencodeurs parcimonieux peuvent également être vus d'un point de vue probabiliste comme des
algorithmes maximisant la vraisemblance maximale d'un modèle génératif à variables latentes h. Supposons
disposer d'une distribution jointe explicite
pmodele(x,h) = pmodele(h)pmodele(x|h)
La log vraisemblance peut alors s'écrire
log(pmodele(x)) = log
∑
h
pmodele(x,h)
!
L'autoencodeur approche cette somme juste pour une une valeur de h fortement probable. Pour cette valeur,
on maximise alors
log(pmodele(x,h)) = log(pmodele(h))+log(pmodele(x|h))
et log(pmodele(h)) peut être utilisée pour introduire de la parcimonie.
Par exemple si pmodele(hi) =λ
2e−β|hi| (Laplace prior), alors
−log(pmodele(h)) =
|H |
∑
i=1

λ|hi|−logλ
2

= Ω(h)+c
et l'on retrouve une régularisation ℓ1 (méthode Lasso).
3.2-
Autoencodeurs contractifs
Une autre stratégie de régularisation consiste à faire dépendre Ωdu gradient du code en fonction des
entrées :
Ω(x,h) =
|H |
∑
i=1
∥∇xhi∥2=
∂f(x,wE)
∂x
2
F
où ∥.∥F est la norme de Frobenius. Le modèle apprend alors une fonction qui change peu lorsque x varie
peu. Puisque la pénalité n'est appliquée que sur les exemples de S, les informations capturées dans le code
concernent la distribution des données d'entraˆınement, et plus précisément la variété sur laquelle vivent les
données de S. En ce sens, ces autoencodeurs sont à rapprocher des méthodes de Manifold Learning.
3.3-
Autoencodeurs de débruitage
Plutôt que d'ajouter un terme à la fonction de perte, on peut directement changer cette dernière pour ap-
prendre des caractéristiques utiles des données.
Un autoencodeur de débruitage considère la fonction de perte
ℓ(x,g

f(˜x;wE);wD)

où ˜x est une version de x bruitée par une distribution conditionnelle C(˜x,x). L'autoencodeur apprend alors
une distribution de reconstruction pR(x | ˜x) selon l'algorithme 1 (figure 3-3).
L'apprentissage peut être vu comme une descente de gradient stochastique de
−Ex∼pS (x)E˜x∼C(˜x,x)

logpdecodeur(x|h = f(˜x,wE),wD)

## Page 5

tant que non stop faire
Tirer un exemple x de S
Tirer ˜x selon C(˜x,x)
Estimer pR(x | ˜x) = pdecodeur(x|h,wD) = g(h,wD) où h = f(˜x,wE)
FIGURE 3-3 – Autoencodeur de débruitage sur les données MNIST. Les images x (ligne du haut) sont
corrompues par un bruit gaussien centré de variance unité (deuxième ligne). Un autoencodeur de débruitage
est ensuite entraˆıné. Le code h de taille 32 est visualisé (troisième ligne) sous la forme d'images 8×4. Le
décodeur produit les images débruitées de la dernière ligne.
4-
AUTOENCODEURS VARIATIONNELS
Le dernier modèle d'autoencodeurs que nous abordons fait le lien avec la section suivante sur les réseaux
antagonistes générateurs.
Les autoencodeurs variationnels (VAE) [1] sont des modèles génératifs. Ce ne sont pas à proprement parler
des autoencodeurs tels que nous les avons abordés dans les paragraphes précédents, ils empruntent juste
une architecture similaire (figure 4-4), d'où leur nom.
Au lieu d'apprendre f(.,wE) et g(.,wD), un autoencodeur variationnel apprend des distributions de proba-
bilité pencodeur(h|x,wE) et pdecodeur(x|h,wD).
Apprendre des distributions plutôt que des fonctions déterministes présente plusieurs avantages, et notam-
ment :
— les données d'entrée peuvent être bruitées, et un modèle de distribution px peut être plus utile
— il est possible d'utiliser pdecodeur(x|h,wD) pour échantillonner h puis x, et donc de générer des
données ayant des statistiques similaires aux éléments de S (figure 4-5).
Abordons ces autoencodeurs sous l'angle des modèles génératifs. Supposons que nous voulions générer
des points suivant la distribution px. Plutôt que d'inférer directement sur cette distribution, nous pouvons
utiliser des variables latentes (le code des autoencodeurs). Les modèles à variables latentes font l'hypothèse
que les données x sont issues d'une variable non observée h. S'il peut être difficile de modéliser directement
px, il peut être plus facile de choisira priori une distribution ph et chercher à modéliser px|h.
Pour générer x ∼px, un autoencodeur variationnel tire donc tout d'abord h ∼ph. h est ensuite passé à un

## Page 6

h
Decodeur
Encodeur
x
ˆx
pencodeur(h|.)
pdecodeur(.|h)
h ∼N (µ, )
FIGURE 4-4 – Architecture générale d'un autoencodeur variationnel
réseau de neurones et x est finalement tiré selon pdecodeur(x|h,wD). L'entraˆınement est réalisé en maximisant
la borne inférieure variationnelle :
L(q) = Eh∼q(h|x)log

pdecodeur(x|h,wD)

−KL

q(h|x)||ph

où KL est la divergence de Kullback Leibler déjà rencontrée dans les autoencodeurs parcimonieux. Le pre-
mier terme de L(q) est la log vraisemblance de la reconstruction trouvée dans les autoencodeurs classiques,
tandis que le second terme tend à rapprocher la distribution a posteriori q(h|x) et le modèle a priori ph.
Dans les techniques classiques d'inférence, q est approché par optimisation. Dans les autoencodeurs varia-
tionnels, on entraˆıne un encodeur paramétrique (un réseau de neurones paramétré par wE) qui produit les
paramètres de q. Tant que h est continue, il est donc possible de rétropropager à travers les tirages de h
effectués selon q(h|x) = q(h|f(x;wE)) pour obtenir le gradient par rapport à wE. L'apprentissage consiste
alors simplement à maximiser L par rapport à (wE,wD).
Il est courant de choisir comme prior ph une loi normale centrée réduite N (0,I). Cette simplicité appa-
rente ne réduit pas le pouvoir d'expression du modèle si l'effort est fait sur l'optimisation de la distribution
pdecodeur(x|h,wD). L'encodeur E est alors un réseau de neurones générant des paramètres de distribution de
q dans H , soit un vecteur de moyenne µ et une matrice de covariance .
Notons enfin que la rétropropagation du gradient nécessite une astuce de calcul dans H , dite astuce de repa-
ramétrisation : la génération de h ∼pencodeur(h|x,wE) se fait effectivement en tirant une variable aléatoire
ε ∼N (0,I), puis en calculant h=µ + Σ1/2ε. L'échantillonnage se fait alors seulement pour ε, qui n'a pas
besoin d'être rétropropagé.
FIGURE 4-5 – Visualisation de l'espace latent H = R2ap-
pris par un autoencodeur variationnel sur les données MNIST.
Pour chaque valeur hi discrétisée sur H est affichée une
image x ∼pdecodeur(x|hi,wD). Les chiffres de la même classe
sont groupés dans cet espace, et les axes de H ont une in-
terprétation (l'axe horizontal semble souligner le caractère
"penché" des chiffres)

## Page 7

Les squelettes notebook vous étant donnés, il est demandé de construire deux auto-encodeurs :
1. un premier avec un encodeur et un décodeur définis par des perceptrons multicouches (figure 5-6-(a))
2. un second dont l'encodeur et le décodeur sont composés de réseaux convolutifs (figure 5-6-(b))
Vous ferez varier les paramètres de vos autoencodeurs (nombre de neurones sur les couches cachées, lear-
ning rate, nombre d'itérations, taille des batchs...), et observerez :
— l'espace latent de l'autoencodeur;
— les images reconstruites pour les deux autoencodeurs produits, et vous jugerez de la qualité de la
reconstruction.
5.2-
Autoencodeur de débruitage
Réalisez un autoencodeur permettant de réaliser du débruitage d'image. En vous appuyant sur la partie
précédente, apprenez le modèle en présentant des données corrompues (changer les valeurs aléatoirement
pour p% des pixels de l'image d'entrainement).