---
source: ../data/raw/theory/07 - Transformers.pdf
ext: .pdf
pages: 10
---

# 07 - Transformers

## Page 2

1-
MOTIVATION
Pour motiver l'utilisation de transformers, considérons le texte suivant :
"Le restaurant a refusé de me servir un sandwich au jambon parce qu'il ne cuisine que des plats végétariens.
Finalement, ils m'ont donné deux tranches de pain. L'ambiance était tout aussi bonne que la nourriture et
le service."
L'objectif est de concevoir un réseau pour traiter ce texte dans une représentation adaptée aux tâches
ultérieures. Par exemple, il pourrait être utilisé pour classer l'avis comme positif ou négatif ou pour répondre
à des questions telles que "Le restaurant sert-il de la viande?
Trois observations immédiates peuvent être effectuées :
1. l'entrée codée peut être très grande. Dans ce cas, chacun des 41 mots pourrait être représenté par
un vecteur de longueur 1024, de sorte que l'entrée codée serait de longueur 41×1024=41984, même
pour ce petit passage. Un corps de texte de taille plus réaliste peut comporter des centaines, voire des
milliers de mots, de sorte que les réseaux complètement connectés ne sont pas utilisables en pratique.
2. l'une des caractéristiques des problèmes de reconnaissance automatique du langage est que chaque
entrée (une ou plusieurs phrases) est de longueur différente; il n'est donc même pas évident d'ap-
pliquer un réseau complètement connecté. Ces observations suggèrent que le réseau devrait partager
des paramètres entre les mots à différentes positions d'entrée, de la même manière que les réseaux
convolutifs partagent des paramètres entre différentes positions d'image.
3. le langage est ambigu : la syntaxe seule ne permet pas de savoir si le pronom "il" fait référence au
restaurant ou au sandwich au jambon. Pour comprendre le texte, le mot "il" doit être relié d'une
manière ou d'une autre au mot "restaurant". Dans le langage des transformers, le premier mot doit
prêter attention au second. Cela implique qu'il doit y avoir des liens entre les mots et que la force de
ces liens dépend des mots eux-mêmes. En outre, ces liens doivent s'étendre sur de grandes parties du
texte. Par exemple, le mot "L'" dans la dernière phrase fait également référence au restaurant.
2-
MÉCANISME D'ATTENTION
2.1-
Mise en place
Un modèle de traitement de texte (i) utilise le partage des paramètres pour traiter les longs passages d'entrée
de différentes longueurs et (ii) contient des connexions entre les représentations de mots qui dépendent des
mots eux-mêmes. Le transformer acquiert ces deux propriétés en utilisant un mécanisme d'(auto-)attention.
Une couche standard d'un réseau de neurones prend en entrée un vecteur x ∈Rdet calcule une sortie du
type
f(x) = ReLU(wTx+b)
Un bloc d'attention A() prend N entrées x1,···xN de taille Rdet renvoie N vecteurs de sortie de la même
taille. Dans le contexte du traitement automatique du langage, chaque entrée représente un mot ou un
fragment de mot. Tout d'abord, un ensemble de vecteurs est calculé pour chaque entrée
∀i ∈[[1,N]] vi = WT
vxi+bv,bv∈Rd,Wv∈Md(R)
Les poids et biais Wv,bv sont les mêmes pour toutes les entrées. Puis les vecteurs de sortie sont calculés par
∀j ∈[[1,N]] A j(x1,···xN) =
N
∑
i=1
a(xi,x j)vi

## Page 3

∀i ∈[[1,N]] qi
=
WT
qxi+bq
ki
=
WT
kxi +bk
où les qi (respectivement ki) sont les requêtes (resp. clés). Ces dénominations proviennent de la théorie des
bases de données.
Un produit scalaire entre requêtes et clés est alors effectué, et passé à un softmax (pour assurer la positivité
et la somme à un)
a(xi,xj) =
exp(kT
iqj)
N
∑
l=1
exp(kT
lqj)
Le prodiut scalaire entre requête et clé donne une mesure de similarité entre ces deux entités, et l'attention
a(•,xj) dépend donc de la similarité entre qj et toutes les clés.
Cette approche permet d'avoir un jeu de paramètres partagé entre toutes les entrées (Wv,bv,Wq,bq,Wk,bk),
indépendant de N et le réseau correspondant peut être appliqué à des entrées de longueur quelconque.
2.2-
Formulation matricielle
En formant la matrice X ∈Md,N(R) dont les colonnes sont les xi, alors le mécanisme d'attention peut
s'écrire :
V(X)
=
bv1T+WvX
Q(X)
=
bq1T+WqX
K(X)
=
bk1T+WkX
A(X)
=
V(X).Softmax(K(X)TQ(X))
So ftmax appliquant des fonctions softmax indépendantes sur chaque colonne de la matrice argument.
2.3-
Extensions
Le mécanisme précédent, dit d'auto-attention (self attention) eest décliné en plusieurs variantes très utilisées
en pratique.
2.3.1-
Encodage positionnel
Le mécanisme d'auto-attention ne tient pas compte d'une information importante : le calcul est le même
quel que soit l'ordre des entrées xi. Plus précisément, il est équivariant par rapport aux permutations des
entrées. Cependant, l'ordre est important lorsque les entrées correspondent aux mots d'une phrase. Il existe
alors deux approches principales pour intégrer les informations de position :
1. l'encodage positionnel absolu : une matrice encodant l'information positionnelle P est ajoutée aux
entrées X. Chaque colonne de P est unique et contient une information de position de l'entrée corres-
pondante. P peut être apprise ou fixée.
2. l'encodage positionnel absolu : l'entrée d'un mécanisme d'auto-attention peut être une phrase entière,
plusieurs phrases ou un simple fragment de phrase, et la position absolue d'un mot est beaucoup
moins importante que la position relative entre deux entrées. Si le système connaˆıt la position abso-
lue des deux entrées, la position relative peut être déterminée, mais les codages positionnels relatifs
encodent directement cette information. Chaque élément de la matrice d'attention correspond à un
décalage particulier entre la position pq de la requête et la position pk de la clé. Les codages po-
sitionnels relatifs apprennent un paramètre πpq,pk pour chaque décalage et l'utilisent pour modifier

## Page 4

Les produits scalaires dans le calcul de l'attention peuvent avoir de grandes amplitudes et déplacer les
arguments de la fonction softmax dans une région où la plus grande valeur domine. De petites modifications
des entrées de la fonction softmax ont désormais peu d'effet sur la sortie (les gradients sont très faibles),
ce qui rend le modèle difficile à entraˆıner. Pour éviter cet inconvénient, les produits scalaires sont mis à
l'échelle par la racine carrée de la dimension dq des requêtes et des clés :
A(X) = V(X).Softmax(K(X)TQ(X)
pdq
)
2.3.3-
Mécanisme d'auto attention multiple
H ensembles de requêtes et clés sont calculés
Vh(X)
=
bvh1T+WvhX
Qh(X)
=
bqh1T+WqhX
Hh(X)
=
bkh1T+WkhX
Ah(X)
=
Vh(X).Softmax(Kh(X)TQh(X)
pdq
)
Ah(X) est le h-ième mécanisme d'attention ou tête (head). Typiquement, si la dimension des entrées xi est d
et qu'il y a H têtes, les valeurs, les requêtes et les clés seront toutes de taille d/H pour une implémentation
efficiente. Les sorties de ces mécanismes d'auto-attention sont concaténées verticalement, et une autre trans-
formation linéaire Wc est appliquée pour les combiner
MhA(X) = Wc[A1(X)T···AH(X)T]T
Les têtes multiples semblent être nécessaires au bon fonctionnement du transformer, on pense qu'elles
rendent le réseau d'auto-attention plus résistant aux mauvaises initialisations.
2.4-
Transformers
L'auto-attention n'est qu'une partie d'un mécanisme plus large : les transformers. Celui-ci se compose d'une
unité d'auto-attention à plusieurs têtes (qui permet aux représentations de mots d'interagir les unes avec les
autres) suivie d'un perceptron multicouches PMC qui opère séparément sur chaque mot. Les deux unités
sont des réseaux résiduels (leur sortie est ajoutée à l'entrée d'origine). En outre, il est courant d'ajouter
une opération de normalisation de couche LayerNorm après les réseaux d'auto-attention et les perceptrons
multicouches. La séquence d'opérations complète peut être décrite par
X
=
X+MhA(X)
X
=
LayerNorm(X)
xi
=
xi +PMC(xi), i ∈[[1,N]]
X
=
LayerNorm(X)
En pratique, les données passent par plusieurs de ces transformers.
3-
LES TRANSFORMERS EN TRAITEMENT AUTOMA-
TIQUE DU LANGAGE (TAL/NLP)
Une chaˆıne classique de traitement en classique en NLP commence par un tokenizer qui divise le texte
en mots ou en fragments de mots. Chacun de ces tokens est ensuite mis en correspondance avec une

## Page 5

Le texte est tout d'abord divisé en unités constitutives plus petites (jetons ou tokens) à partir d'un vocabu-
laire de jetons possibles. Ces jetons ne représentent pas nécessairement ces mots car :
— inévitablement, certains mots (par exemple, des noms propres) ne figureront pas dans le vocabulaire.
— la manière de gérer la ponctuation n'est pas claire, mais elle est importante. Si une phrase se termine
par un point d'interrogation, il faut encoder cette information.
— Le vocabulaire aurait besoin de différents jetons pour les versions d'un même mot avec des suffixes
différents (par exemple, marche, marches, marché, marchés), et il n'y a aucun moyen de clarifier
que ces variations sont liées.
Une approche consisterait à utiliser les lettres et les signes de ponctuation comme vocabulaire, mais cela
impliquerait de découper le texte en très petites parties et d'exiger du réseau subséquent qu'il réapprenne
les relations entre elles.
Dans la pratique, un compromis entre les lettres et les mots complets est utilisé, et le vocabulaire final
comprend à la fois des mots courants et des fragments de mots à partir desquels des mots plus grands et
moins fréquents peuvent être composés. Le vocabulaire est calculé à l'aide d'un tokeniseur de sous-mots
tel que le codage par paires d'octets, qui fusionne de manière gloutonne les sous-chaˆınes les plus courantes
en fonction de leur fréquence.
3.2-
Représentation
Chaque jeton du vocabulaireV est associé à une représentation (embedding) de mot unique, et les représentations
pour l'ensemble du vocabulaire sont stockées dans une matrice We ∈Md,|V|(R). Pour ce faire, les N jetons
d'entrée sont d'abord encodés dans une matrice T ∈M|V|,N(R), où la n-ième colonne correspond au n-ième
jeton et est un vecteur one-hot (un vecteur où chaque entrée est zéro, sauf l'entrée correspondant au jeton,
de valeur 1). Les représentations des entrées sont calculées sous la forme X = WeT et We est appris comme
n'importe quel autre paramètre du réseau. Une taille d typique est de 1024, et une taille totale de vocabulaire
|V| typique est de 30 000, donc ce modèle nécessite de nombreux paramètres à apprendre, avant même la
mise en place des transformers.
3.3-
Transformers
Enfin, la matrice X représentant le texte passe par une série de K transformers (transformer model). Il existe
trois types de ces modèles, décrits dans les paragraphes suivants. Globalement, un encodeur transforme la
représentation du texte en une représentation qui peut prendre en charge une variété de tâches. Un décodeur
prédit le prochain jeton pour poursuivre le texte d'entrée. Les encodeurs-décodeurs sont utilisés dans les
tâches de séquence à séquence, où une chaˆıne de texte est convertie en une autre (par exemple, traduction
automatique).
3.3.1-
Exemple de modèle à encodeur : BERT
BERT est un modèle d'encodeur qui utilise un vocabulaire de 30 000 mots. Les jetons d'entrée sont convertis
en représentations de mots à 1024 dimensions et passent par K=24 transformers. Chacun d'eux contient un
mécanisme d'auto-attention avec 16 têtes. Les requêtes, les clés et les valeurs de chaque tête sont de dimen-
sion 64. La dimension de la couche cachée unique dans le réseau complètement connecté du transformer
est de 4096. Le nombre total de paramètres est de 340 millions. Lors de la publication de BERT, ce nombre
était considéré comme élevé, mais il est aujourd'hui bien inférieur à celui des modèles les plus récents. Les
modèles d'encodeurs comme BERT exploitent l'apprentissage par transfert. Pendant le préapprentissage,
les paramètres de l'architecture du transformer sont appris par auto-supervision (pas besoin de labels) à
partir d'un large corpus de texte. L'objectif est ici que le modèle apprenne des informations générales sur
les statistiques de la langue. Au cours de la phase de fine tuning, le réseau résultant est adapté pour résoudre
une tâche particulière à l'aide d'un plus petit corpus de données d'apprentissage supervisé.

## Page 6

On présente ici une description de haut niveau de GPT3. L'architecture de base est très similaire à celle
du modèle d'encodage et comprend une série de transformers qui opèrent sur les représentations de mots
appris. Cependant, l'objectif est différent. L'encodeur vise à construire une représentation du texte qui
peut être affinée pour résoudre une variété de tâches plus spécifiques. À l'inverse, le décodeur n'a qu'un
seul objectif : générer le jeton suivant dans une séquence. Il peut générer un passage de texte cohérent en
réinjectant la séquence étendue dans le modèle.
3.3.2-.1
Modélisation du langage
: GPT3 construit un modèle linguistique autorégressif. Pour illustrer
ce modèle, considérons la phrase P = "Henri mange beaucoup de viande le soir". Pour simplifier, supposons
que les jetons sont les mots complets. La probabilité de la phrase complète est :
P(P) = P(Henri)P(mange|Henri)P(beaucoup|Henri mange)···P(soir|Henri mange beaucoup de viande le )
3.3.2-.2
auto-attention masquée
: pour entraˆıner un décodeur, on maximise la log-probabilité du texte
d'entrée dans le cadre du modèle autorégressif. L'idéal serait de transmettre la phrase entière et de calculer
simultanément toutes les log-probabilités et tous les gradients. Cependant, cela pose un problème : si on
transmet la phrase complète, le terme qui calcule logP(beaucoup|Henri mange) a accès à la fois à la réponse
attendue "beaucoup" et au contexte suivant "de viande le soir". Par conséquent, le système peut tricher au
lieu d'apprendre à prédire les mots suivants et ne s'entraˆınera pas correctement. Fort heureusement, les
jetons n'interagissent que dans les couches d'auto-attention d'un réseau transformer. Le problème peut
donc être résolu en s'assurant que l'attention portée à la réponse et au contexte est nulle. Pour ce faire, les
produits scalaires correspondants dans le calcul de l'auto-attention sont réglés à −∞avant d'être passés
à la fonction softmax. C'est le principe de l'auto-attention masquée. L'ensemble du réseau du décodeur
fonctionne comme suit. Le texte d'entrée est encodé en jetons, et les jetons sont convertis en embeddings.
Ces derniers sont transmis au réseau de transformers, qui utilisent l'auto-attention masquée, de sorte qu'ils
ne peuvent s'intéresser qu'aux jetons actuels et précédents. Chacune des représentations de sortie peut être
considérée comme représentant une phrase partielle, et pour chacune d'entre elles, l'objectif est de prédire
le jeton suivant dans la séquence.
Après les transformers, une couche linéaire fait correspondre chaque représentation de mot à la taille du vo-
cabulaire, suivie d'une fonction softmax qui convertit ces valeurs en probabilités. Pendant l'apprentissage,
on cherche à maximiser la somme des log-probabilités de l'élément suivant dans la séquence de référence
à chaque position en utilisant une fonction de perte d'entropie croisée multiclasse standard.
3.3.2-.3
Génération de texte
: puisque ce modèle définit un modèle de probabilité sur des séquences
de texte, il peut être utilisé pour échantillonner de nouveaux exemples de texte plausibles. Pour générer à
partir du modèle, on débute par une séquence de texte en entrée (qui peut être simplement un jeton spécial
<start> indiquant le début de la séquence) et on l'introduit dans le réseau, qui produit alors les probabilités
sur les jetons suivants possibles. On peut alors choisir le jeton le plus probable ou échantillonner à partir de
la distribution de probabilités construite. La nouvelle séquence étendue peut être réinjectée dans le réseau
du décodeur qui fournit la distribution de probabilités sur le jeton suivant. En répétant ce processus, on
génère un texte entier.
En pratique, de nombreuses stratégies peuvent rendre le texte de sortie plus cohérent. Par exemple, la re-
cherche par faisceau tient compte des nombreux compléments de phrases possibles pour trouver le plus
probable (qui n'est pas nécessairement trouvé en choisissant de manière gloutonne le mot suivant le plus
probable à chaque étape). L'échantillonnage top-k tire aléatoirement le mot suivant parmi les k possibilités
les plus probables afin d'éviter que le système ne choisisse accidentellement dans la longue traˆıne des jetons
à faible probabilité, ce qui conduirait à une impasse linguistique.
GPT3 est un exemple de LLM (Large Language Model). La longueur des séquences est de 2048 jetons.
Il y a K=96 transformers, chacun calculant une représentation de taille 12288. Dans les couches d'auto
attention, on compte 96 têtes et la dimension des requêtes et des clés est de 128. Tout celà amène à un
nombre de paramètres de 175 milliards, entraˆınés sur 300 milliards de jetons (taille d'un batch : 3.2 million
de jetons)

## Page 7

La traduction entre langues est un exemple de tâche de séquence à séquence. Cette tâche nécessite un
encodeur (pour calculer une bonne représentation de la phrase source) et un décodeur (pour générer la
phrase dans la langue cible). Cette tâche peut être abordée à l'aide d'un modèle encodeur-décodeur. Prenons
l'exemple d'une traduction de l'anglais vers le franc¸ais. L'encodeur rec¸oit la phrase en anglais et la traite
à travers une série de transformers pour créer une représentation de sortie pour chaque jeton. Pendant
l'entraˆınement, le décodeur rec¸oit la traduction de référence en franc¸ais et la fait passer par une série de
transformers qui utilisent l'auto-attention masquée et prédisent le mot suivant à chaque position.
Cependant, les couches du décodeur s'occupent également de la sortie de l'encodeur. Par conséquent,
chaque mot franc¸ais en sortie est conditionné par les mots précédents en sortie et par l'ensemble de la
phrase anglaise qu'il traduit. Pour ce faire, on modifie les transformers du décodeur. Le transformer ori-
ginal du décodeur consistait en une couche d'auto-attention masquée suivie d'un réseau appliqué indivi-
duellement à chaque représentation. Une nouvelle couche d'auto-attention est alors ajoutée entre ces deux
composants, dans laquelle les représentations du décodeur s'intéressent aux représentations de l'encodeur.
Cette méthode utilise une version de l'auto-attention connue sous le nom d'attention encodeur-décodeur
ou d'attention croisée, où les requêtes sont calculées à partir des représentations du décodeur et les clés et
valeurs à partir des représentations de l'encodeur.
4-
LES TRANSFORMERS EN TRAITEMENT D'IMAGES
Le succès des transformers en TAL a conduit à se pencher sur leur utilisation sur des images. L'idée semblait
incongrue, et ce pour deux raisons : il y a beaucoup plus de pixels dans une image que de mots dans
une phrase, de sorte que la complexité quadratique de l'auto-attention constitue un goulot d'étranglement
pratique. De plus, les réseaux convolutifs ont un bon biais inductif parce que chaque couche est équivariante
à la translation spatiale et qu'ils prennent en compte la structure 2D de l'image. Ce qu'il faudrait apprendre
dans un réseau transformer. Malgré cela, les réseaux transformers ont désormais éclipsé les performances
des réseaux convolutifs pour entre autres la classification d'images. Cela s'explique en partie par l'échelle
à laquelle ils peuvent être construit et par les grandes quantités de données qui peuvent être utilisées pour
pré-entraˆıner les réseaux.
4.1-
ImageGPT
ImageGPT est un décodeur. Il construit un modèle autorégressif de pixels qui assimile une image partielle
et prédit la valeur du pixel suivant. La complexité quadratique du réseau de transformers signifie que le plus
grand modèle (qui contient 6,8 milliards de paramètres) ne peut fonctionner que sur des images de taille
64×64. En outre, pour que le système soit viable, l'espace colorimétrique RVB original de 24 bits a dû
originellement être quantifié en un espace colorimétrique de neuf bits, de sorte que le système assimile (et
prédit) l'un des 512 jetons possibles à chaque position. Les images sont naturellement des objets 2D, mais
ImageGPT apprend simplement un codage positionnel différent pour chaque pixel. Il doit donc apprendre
que chaque pixel a une relation étroite avec ses voisins précédents ainsi qu'avec les pixels voisins de la
rangée supérieure.
La représentation interne de ce décodeur a été utilisée comme base pour la classification des images. Les
représentations des pixels finales sont moyennées et une couche linéaire les met en correspondance avec
des activations qui passent par une couche softmax pour prédire les probabilités de classe. Le système est
pré-entraˆıné sur un large corpus d'images web, puis affiné sur la base de données ImageNet redimensionnée
à 48×48 pixels à l'aide d'une fonction de perte qui contient à la fois un terme d'entropie croisée pour la
classification des images et un terme de perte générative pour la prédiction des pixels. Malgré l'utilisation
d'une grande quantité de données d'apprentissage externes, le système a obtenu un taux d'erreur de 27,4%
sur ImageNet. Ce taux est inférieur à celui des architectures convolutives de l'époque, mais reste impres-
sionnant compte tenu de la petite taille de l'image d'entrée; sans surprise, il ne parvient pas à classer les
images où l'objet cible est petit ou mince.

## Page 8

ViT s'est attaqué au problème de la résolution de l'image en divisant l'image en patchs de 16×16 . Chaque
patch est mis en correspondance avec une dimension inférieure par le biais d'une transformation linéaire
apprise, et ces représentations sont introduites dans le réseau du transformer. Les codages positionnels 1D
standard sont appris. Il s'agit d'un modèle encodeur avec un jeton <cls>. Cependant, contrairement à
BERT, il utilise un pré-entraˆınement supervisé sur une grande base de données de 303 millions d'images
étiquetées provenant de 18 000 classes. Le jeton <cls> est mappé via une couche finale du réseau pour
créer des activations qui sont introduites dans une fonction softmax pour générer des probabilités de classe.
Après le pré-entraˆınement, le système est appliqué en classification en remplac¸ant la couche finale par
une couche qui correspond au nombre de classes souhaité et qui est ajustée par fine tuning. Ce système a
obtenu un taux d'erreur de 11,45% pour le top 1 sur ImageNet. Cependant, il n'a pas obtenu d'aussi bons
résultats que les meilleurs réseaux convolutifs contemporains sans pré-entraˆınement supervisé. Le fort biais
inductif des réseaux convolutifs ne peut être surmonté que que par l'utilisation de quantités extrêmement
importantes de données d'entraˆınement.
5-
PARTIE PRATIQUE
Vu les temps d'entraˆınement et les bases de données nécessaires, il est impossible de proposer de faire tour-
ner un transformer pendant cette séance. Bien que la couche tfm.nlp.layers.TransformerEncoderBlock
existe dans la version 2.13 de Tensorflow, on se propose donc ici d'implémenter un Transformer de bout en
bout, et plus particulièrement le travail séminal sur ce sujet [1] (figure 5-1)
FIGURE 5-1 – Architecture proposée dans [1]
Vous avez à disposition un certain nombre d'éléments constitutifs de cette architecture, d'autres sont à

## Page 10

[1] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez, Ł ukasz
Kaiser, and Illia Polosukhin. Attention is all you need. In I. Guyon, U. Von Luxburg, S. Bengio,
H. Wallach, R. Fergus, S. Vishwanathan, and R. Garnett, editors, Advances in Neural Information
Processing Systems, volume 30. Curran Associates, Inc., 2017.