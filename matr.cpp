

#include "Nomad/nomad.hpp"
#include "Algos/Mads/Mads.hpp"
#include "Algos/Mads/MadsMegaIteration.hpp"
#include "Algos/SubproblemManager.hpp"
#include "Evaluator.hpp"
#include "Problem.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <vector>
using Vec = std::vector<double>;
// CustomSearchMethodSOLAR.cpp
// Etape 1 : integration de SOLAR1 / MAXNRG_H1 dans l'exemple officiel
// CustomSearchMethod de NOMAD 4.6.0.
//
// IMPORTANT : cette version sert d'abord a valider l'integration SOLAR1.
// Le callback USER_SEARCH reste volontairement simple. La projection
// curviligne sera ajoutee seulement apres validation de cette version.
static constexpr size_t N = 9;
static constexpr size_t INTEGER_INDEX = 5; // x6
static constexpr double LB[N] = {
1.0, 1.0, 20.0, 1.0, 1.0, 125.0, 1.0, 0.0, 0.0
};
// UB[5] n'est pas utilisee comme borne NOMAD : x6 n'a pas de borne
// superieure dans les parametres de la baseline.
static constexpr double UB[N] = {
40.0, 40.0, 250.0, 30.0, 30.0,
std::numeric_limits<double>::infinity(),
89.0, 20.0, 20.0
};
static constexpr double H_TOL_FINAL = 1e-10;
static bool g_bestFound = false;
static double g_bestF = std::numeric_limits<double>::infinity();
static double g_bestH = std::numeric_limits<double>::infinity();
static Vec g_bestX;
// ============================================================
// MBTR : HISTORIQUE DES EVALUATIONS REELLES DE SOLAR1
// ============================================================
struct MBTRDataPoint
{
Vec x;
double f;
double c1;
double c5;
};
static std::vector<MBTRDataPoint> g_mbtrData;
// ============================================================
// MBTR : MODELE QUADRATIQUE LOCAL
// ============================================================
struct MBTRQuadraticModel
{
double a = 0.0;
Vec gradient = Vec(N, 0.0);
std::vector<Vec> hessian =
std::vector<Vec>(N, Vec(N, 0.0));
Vec centre = Vec(N, 0.0);
Vec scales = Vec(N, 1.0);
bool valid = false;
};

// ============================================================
// MBTR : EVALUATION DU MODELE QUADRATIQUE
// ============================================================
static bool loadNormalization(
const std::string& filename,
MBTRQuadraticModel& model)
{
std::ifstream file(filename);
if (!file)
{
std::cerr << "[MBTR] Impossible d'ouvrir : "
<< filename << std::endl;
return false;
}
std::string line;
if (!std::getline(file, line) ||
line != "variable,centre,echelle")
{
std::cerr << "[MBTR] En-tete CSV invalide."
<< std::endl;
return false;
}
// Lecture des neuf centres et echelles
for (size_t i = 0; i < N; ++i)
{
if (!std::getline(file, line))
return false;
std::istringstream iss(line);
std::string variable, centreStr, scaleStr;
if (!std::getline(iss, variable, ',') ||
!std::getline(iss, centreStr, ',') ||
!std::getline(iss, scaleStr, ','))
return false;
if (variable != "x" + std::to_string(i + 1))
return false;
try
{
model.centre[i] = std::stod(centreStr);
model.scales[i] = std::stod(scaleStr);
}
catch (...)
{
return false;
}
if (!std::isfinite(model.centre[i]) ||
!std::isfinite(model.scales[i]) ||
model.scales[i] <= 0.0)
return false;
}
// Rejeter toute ligne supplementaire
if (std::getline(file, line))
return false;
return true;
}

// MBTR : lecture des coefficients quadratiques
static bool loadQuadraticCoefficients(
const std::string& filename,
MBTRQuadraticModel& modelF,
MBTRQuadraticModel& modelC1,
MBTRQuadraticModel& modelC5)
{
std::ifstream file(filename);
if (!file)
{
std::cerr << "[MBTR] Impossible d'ouvrir : "
<< filename << std::endl;
return false;
}
std::string line;
if (!std::getline(file, line) ||
line != "modele,type,index,valeur")
{
std::cerr << "[MBTR] En-tete coefficients invalide."
<< std::endl;
return false;
}
// Suivi des coefficients deja lus
bool seen[3][55] = {};
size_t count = 0;
// Lecture des lignes du CSV
while (std::getline(file, line))
{
std::istringstream iss(line);
std::string nom;
std::string type;
std::string indexStr;
std::string valeurStr;
if (!std::getline(iss, nom, ',') ||
!std::getline(iss, type, ',') ||
!std::getline(iss, indexStr, ',') ||
!std::getline(iss, valeurStr, ','))
{
std::cerr << "[MBTR] Ligne CSV invalide."
<< std::endl;
return false;
}
// Identification du modele
int modelIndex = -1;
if (nom == "f")
modelIndex = 0;
else if (nom == "c1")
modelIndex = 1;
else if (nom == "c5")
modelIndex = 2;
else
return false;
// Identification du type de coefficient
bool affine = false;
if (type == "affine")
affine = true;
else if (type != "quadratique")
return false;
// Validation de l'indice et de la valeur
int index = -1;
double valeur = 0.0;
try
{
size_t posIndex = 0;
size_t posValeur = 0;
index = std::stoi(indexStr, &posIndex);
valeur = std::stod(valeurStr, &posValeur);
if (posIndex != indexStr.size() ||
posValeur != valeurStr.size())
return false;
}
catch (...)
{
return false;
}
const int limite = affine ? 10 : 45;
if (index < 0 || index >= limite ||
!std::isfinite(valeur))
return false;
const int globalIndex = affine ? index : 10 + index;
if (seen[modelIndex][globalIndex])
return false;
seen[modelIndex][globalIndex] = true;
// Selection du modele correspondant
MBTRQuadraticModel* model = nullptr;
if (modelIndex == 0)
model = &modelF;
else if (modelIndex == 1)
model = &modelC1;
else
model = &modelC5;
// Stockage des coefficients affines
if (affine)
{
if (index == 0)
model->a = valeur;
else
model->gradient[index - 1] = valeur;
}
// Reconstruction de la Hessienne symetrique
if (!affine)
{
if (index < 9)
{
model->hessian[index][index] = valeur;
}
else
{
int k = 9;
for (size_t i = 0; i < N; ++i)
{
for (size_t j = i + 1; j < N; ++j)
{
if (k == index)
{
model->hessian[i][j] = valeur;
model->hessian[j][i] = valeur;
}
++k;
}
}
}
}
++count;
}
// Verification de la completude des 165 coefficients
if (count != 165)
return false;
for (int m = 0; m < 3; ++m)
{
for (int j = 0; j < 55; ++j)
{
if (!seen[m][j])
return false;
}
}
std::cout << "[MBTR] Coefficients lus : "
<< count << std::endl;
return true;
}

// MBTR : evaluation du modele quadratique
static double evaluateQuadraticModel(
const MBTRQuadraticModel& model,
const Vec& x)
{
if (!model.valid || x.size() != N)
return std::numeric_limits<double>::quiet_NaN();
Vec z(N, 0.0);
for (size_t i = 0; i < N; ++i)
{
if (model.scales[i] <= 0.0)
return std::numeric_limits<double>::quiet_NaN();
z[i] = (x[i] - model.centre[i]) / model.scales[i];
}
double value = model.a;
for (size_t i = 0; i < N; ++i)
value += model.gradient[i] * z[i];
for (size_t i = 0; i < N; ++i)
for (size_t j = 0; j < N; ++j)
value += 0.5 * z[i] * model.hessian[i][j] * z[j];
return value;
}

// ============================================================
// MBTR : EVALUATEUR DES MODELES QUADRATIQUES
// ============================================================
class MBTR_ModelEvaluator : public NOMAD::Evaluator
{
public:
MBTR_ModelEvaluator(
const std::shared_ptr<NOMAD::EvalParameters>& p,
const MBTRQuadraticModel& modelF,
const MBTRQuadraticModel& modelC1,
const MBTRQuadraticModel& modelC5)
: NOMAD::Evaluator(p, NOMAD::EvalType::BB),
_modelF(modelF),
_modelC1(modelC1),
_modelC5(modelC5)
{}
bool eval_x(
NOMAD::EvalPoint& x,
const NOMAD::Double& hMax,
bool& countEval) const override;
private:
MBTRQuadraticModel _modelF;
MBTRQuadraticModel _modelC1;
MBTRQuadraticModel _modelC5;
};

// ============================================================
// MBTR : EVALUATION DES MODELES SANS APPEL SOLAR1
// ============================================================
bool MBTR_ModelEvaluator::eval_x(
NOMAD::EvalPoint& x,
const NOMAD::Double& hMax,
bool& countEval) const
{
(void)hMax;
Vec point(N, 0.0);
for (size_t i = 0; i < N; ++i)
point[i] = x[i].todouble();
const double fModel =
evaluateQuadraticModel(_modelF, point);
const double c1Model =
evaluateQuadraticModel(_modelC1, point);
const double c5Model =
evaluateQuadraticModel(_modelC5, point);
// MBTR : contraintes analytiques exactes
const double PI = std::acos(-1.0);
const double c2 =
(PI / 180.0)
point[2] * point[2]
(point[8] * point[8] - point[7] * point[7])
point[6]
1.95e6;
const double c3 = 2.0 * point[0] - point[2];
const double c4 = point[7] - point[8];
// MBTR : verifier les sorties avant transmission
if (!std::isfinite(fModel) ||
!std::isfinite(c1Model) ||
!std::isfinite(c2) ||
!std::isfinite(c3) ||
!std::isfinite(c4) ||
!std::isfinite(c5Model))
{
countEval = false;
return false;
}
// Ordre NOMAD : f c1 c2 c3 c4 c5
std::ostringstream oss;
oss << std::setprecision(17)
<< fModel << " "
<< c1Model << " "
<< c2 << " "
<< c3 << " "
<< c4 << " "
<< c5Model;
x.setBBO(oss.str());
countEval = true;
return true;
}
class My_Evaluator : public NOMAD::Evaluator
{
public:
explicit My_Evaluator(const std::shared_ptr<NOMAD::EvalParameters>& p)
: NOMAD::Evaluator(p, NOMAD::EvalType::BB)
{}
~My_Evaluator() override = default;
bool eval_x(NOMAD::EvalPoint& x,
const NOMAD::Double& hMax,
bool& countEval) const override;
};
bool My_Evaluator::eval_x(
NOMAD::EvalPoint& x,
const NOMAD::Double& hMax,
bool& countEval) const
{
(void)hMax;
std::cout << "[MBTR] Entree My_Evaluator::eval_x."
<< std::endl;
double solarPoint[N];
for (size_t i = 0; i < N; ++i)
{
solarPoint[i] = x[i].todouble();
}
// ========================================================
// CONTRAINTES A PRIORI
// ========================================================
const double PI = std::acos(-1.0);
// c2 : surface du champ solaire
const double c2 =
(PI / 180.0)
solarPoint[2] * solarPoint[2]
(
solarPoint[8] * solarPoint[8]
solarPoint[7] * solarPoint[7]
)
solarPoint[6]
1.95e6;
// c3 : hauteur de la tour
const double c3 =
2.0 * solarPoint[0] - solarPoint[2];
// c4 : distances minimale et maximale
const double c4 =
solarPoint[7] - solarPoint[8];
// ========================================================
// BARRIERE EXTREME A PRIORI
// ========================================================
if (c2 > 0.0 || c3 > 0.0 || c4 > 0.0)
{
// Aucune simulation SOLAR couteuse.
countEval = false;
// Les valeurs f, c1 et c5 ne sont pas connues.
//
// 1e20 est ici une sentinelle, PAS un objectif
// calcule. La violation EB positive rend ce
// candidat inadmissible dans NOMAD.
//
// Les valeurs analytiques c2, c3 et c4
// sont conservees exactement.
std::ostringstream oss;
oss << std::setprecision(17)
<< 1e20 << " "
<< 1e20 << " "
<< c2 << " "
<< c3 << " "
<< c4 << " "
<< 1e20;
x.setBBO(oss.str());
return true;
}
// ========================================================
// EVALUATION SOLAR
// ========================================================
std::cout << "[MBTR] Contraintes analytiques passees."
<< std::endl;
std::vector<Problem> problems;
create_problems(problems);
std::cout << "[MBTR] Problemes SOLAR crees."
<< std::endl;
const Problem* pb =
find_problem(problems, "1");
if (pb == nullptr)
{
std::cerr
<< "[SOLAR1] MAXNRG_H1 introuvable."
<< std::endl;
countEval = false;
return false;
}
std::ostringstream outputStream;
::Evaluator solarEvaluator(
pb,
outputStream
);
solarEvaluator.set_x(solarPoint);
const int xIndex = 0;
const int solarSeed = 0;
const double fidelity = 1.0;
const int replications = 1;
bool simulationCompleted = false;
bool solarCountEval = false;
bool verbose = false;
std::string errorMessage;
solarEvaluator.eval_x(
xIndex,
solarSeed,
fidelity,
replications,
simulationCompleted,
solarCountEval,
errorMessage,
verbose
);
// ========================================================
// ECHEC OU INTERRUPTION SOLAR
// ========================================================
if (!simulationCompleted)
{
std::cerr
<< "[SOLAR1] Simulation interrompue : "
<< errorMessage
<< std::endl;
countEval = solarCountEval;
return false;
}
// ========================================================
// SORTIES SOLAR
// ========================================================
solarEvaluator.display_outputs();
const std::string outputs =
outputStream.str();
if (outputs.empty())
{
std::cerr
<< "[SOLAR1] Aucune sortie."
<< std::endl;
countEval = solarCountEval;
return false;
}
// f c1 c2 c3 c4 c5
x.setBBO(outputs);
// ========================================================
// MEILLEURE SOLUTION REALISABLE
// ========================================================
std::istringstream values(outputs);
double fValue = 0.0;
double cValue = 0.0;
double hSquared = 0.0;
if (values >> fValue)
{
bool completeOutputs = true;
for (size_t i = 0; i < 5; ++i)
{
if (!(values >> cValue))
{
completeOutputs = false;
break;
}
const double violation =
std::max(0.0, cValue);
hSquared +=
violation * violation;
}
if (completeOutputs)
{
const double hValue =
std::sqrt(hSquared);
if (hValue <= H_TOL_FINAL &&
(!g_bestFound || fValue < g_bestF))
{
g_bestFound = true;
g_bestF = fValue;
g_bestH = hValue;
g_bestX.assign(N, 0.0);
for (size_t i = 0; i < N; ++i)
{
g_bestX[i] =
x[i].todouble();
}
}
}
}
// MBTR : enregistrer les evaluations reelles valides
{
std::istringstream mbtrStream(outputs);
double y[6];
bool valid = true;
for (double& v : y)
{
if (!(mbtrStream >> v) || !std::isfinite(v))
{
valid = false;
break;
}
}
if (valid)
{
bool duplicate = false;
for (const auto& point : g_mbtrData)
{
if (point.x == Vec(solarPoint, solarPoint + N))
{
duplicate = true;
break;
}
}
if (!duplicate)
{
MBTRDataPoint point;
point.x.assign(solarPoint, solarPoint + N);
point.f = y[0];
point.c1 = y[1];
point.c5 = y[5];
g_mbtrData.push_back(point);
}
}
}
countEval = solarCountEval;
return true;
}
static void initAllParams(const std::shared_ptr<NOMAD::AllParameters>& p,
int nomadSeed)
{
p->setAttributeValue("DIMENSION", N);
p->setAttributeValue("SEED", nomadSeed);
NOMAD::BBInputTypeList inputTypes = {
NOMAD::BBInputType::CONTINUOUS,
NOMAD::BBInputType::CONTINUOUS,
NOMAD::BBInputType::CONTINUOUS,
NOMAD::BBInputType::CONTINUOUS,
NOMAD::BBInputType::CONTINUOUS,
NOMAD::BBInputType::INTEGER,
NOMAD::BBInputType::CONTINUOUS,
NOMAD::BBInputType::CONTINUOUS,
NOMAD::BBInputType::CONTINUOUS
};
p->setAttributeValue("BB_INPUT_TYPE", inputTypes);
// Budget expérimental : 100 évaluations boîte noire.
p->setAttributeValue("MAX_BB_EVAL", 10);
// Cadre initial identique a la reference x6 >= 1
NOMAD::ArrayOfDouble initialFrame(
std::vector<double>{
5.0, 5.0, 20.0,
2.0, 2.0, 20.0,
5.0, 2.0, 2.0
}
);
p->setAttributeValue(
"INITIAL_FRAME_SIZE",
initialFrame
);

NOMAD::Point x0(N);
x0[0] = 8.0;
x0[1] = 8.0;
x0[2] = 150.0;
x0[3] = 7.0;
x0[4] = 7.0;
x0[5] = 250.0;
x0[6] = 45.0;
x0[7] = 0.5;
x0[8] = 5.0;
p->setAttributeValue("X0", x0);
p->setAttributeValue(
"LOWER_BOUND",
NOMAD::ArrayOfDouble(std::vector<double>(LB, LB + N)));
NOMAD::ArrayOfDouble ub(N);
ub[0] = 40.0;
ub[1] = 40.0;
ub[2] = 250.0;
ub[3] = 30.0;
ub[4] = 30.0;
ub[5] = NOMAD::Double(); // x6 : aucune borne superieure
ub[6] = 89.0;
ub[7] = 20.0;
ub[8] = 20.0;
p->setAttributeValue("UPPER_BOUND", ub);
NOMAD::BBOutputTypeList out = {
NOMAD::BBOutputType::OBJ,
// c1 : cout du systeme
NOMAD::BBOutputType::PB,
// c2 : surface du champ
NOMAD::BBOutputType::EB,
// c3 : 2x1 - x3 <= 0
NOMAD::BBOutputType::EB,
// c4 : x8 - x9 <= 0
NOMAD::BBOutputType::EB,
// c5 : capacite du champ
NOMAD::BBOutputType::PB
};
p->setAttributeValue(
"BB_OUTPUT_TYPE",
out
);
p->setAttributeValue("BB_OUTPUT_TYPE", out);
// Meme configuration Search que la baseline.
p->setAttributeValue("QUAD_MODEL_SEARCH", false);
p->setAttributeValue("SPECULATIVE_SEARCH", false);
p->setAttributeValue("NM_SEARCH", false);
// Active uniquement le mecanisme officiel USER_SEARCH.
p->setAttributeValue("USER_SEARCH", true);
// Ne pas activer ADS ici : on veut conserver MADS et son maillage.
p->setAttributeValue("DISPLAY_DEGREE", 3);
p->setAttributeValue(
"DISPLAY_STATS",
NOMAD::ArrayOfString("bbe ( sol ) obj h"));
p->checkAndComply();
}
// ============================================================
// MBTR : PARAMETRES DU SOUS-PROBLEME NOMAD
// ============================================================
static void initMBTRSubproblemParams(
const std::shared_ptr<NOMAD::AllParameters>& p,
const Vec& centre,
const Vec& scales,
double delta,
int nomadSeed)
{
// MBTR : configuration de base du sous-probleme
p->setAttributeValue("DIMENSION", N);
p->setAttributeValue("SEED", nomadSeed);
NOMAD::BBInputTypeList inputTypes(N,
NOMAD::BBInputType::CONTINUOUS);
inputTypes[INTEGER_INDEX] = NOMAD::BBInputType::INTEGER;
p->setAttributeValue("BB_INPUT_TYPE", inputTypes);
// Budget interne : evaluations des modeles uniquement
p->setAttributeValue("MAX_BB_EVAL", 100);
// Desactiver la recherche personnalisee
p->setAttributeValue("USER_SEARCH", false);
// MBTR : validation avant acces aux vecteurs
if (centre.size() != N || scales.size() != N ||
!std::isfinite(delta) || delta <= 0.0)
throw std::invalid_argument("Parametres MBTR invalides");
for (size_t i = 0; i < N; ++i)
{
if (!std::isfinite(centre[i]) ||
!std::isfinite(scales[i]) ||
scales[i] <= 0.0)
throw std::invalid_argument("Normalisation MBTR invalide");
}
// MBTR : bornes locales de la region de confiance
Vec localLB(N, 0.0);
Vec localUB(N, 0.0);
for (size_t i = 0; i < N; ++i)
{
localLB[i] = std::max(
LB[i], centre[i] - scales[i] * delta
);
localUB[i] = std::min(
UB[i], centre[i] + scales[i] * delta
);
}
// MBTR : verification des intervalles locaux
for (size_t i = 0; i < N; ++i)
{
if (!std::isfinite(localLB[i]) ||
!std::isfinite(localUB[i]) ||
localLB[i] > localUB[i])
throw std::invalid_argument("Bornes MBTR invalides");
}
if (std::ceil(localLB[INTEGER_INDEX]) >
std::floor(localUB[INTEGER_INDEX]))
throw std::invalid_argument("Aucun x6 entier admissible");
// MBTR : transmission des bornes locales a NOMAD
p->setAttributeValue(
"LOWER_BOUND",
NOMAD::ArrayOfDouble(localLB)
);
p->setAttributeValue(
"UPPER_BOUND",
NOMAD::ArrayOfDouble(localUB)
);
// MBTR : verifier le centre du sous-probleme
for (size_t i = 0; i < N; ++i)
{
if (centre[i] < localLB[i] ||
centre[i] > localUB[i])
throw std::invalid_argument(
"Centre MBTR hors bornes locales");
}
if (std::abs(centre[INTEGER_INDEX] -
std::round(centre[INTEGER_INDEX])) > 1e-10)
throw std::invalid_argument(
"Centre MBTR : x6 non entier");
// MBTR : point initial du sous-probleme NOMAD
NOMAD::Point x0Sub(N);
for (size_t i = 0; i < N; ++i)
x0Sub[i] = centre[i];
p->setAttributeValue("X0", x0Sub);
// MBTR : types des sorties du sous-probleme
NOMAD::BBOutputTypeList outSub = {
NOMAD::BBOutputType::OBJ,
NOMAD::BBOutputType::PB,
NOMAD::BBOutputType::EB,
NOMAD::BBOutputType::EB,
NOMAD::BBOutputType::EB,
NOMAD::BBOutputType::PB
};
p->setAttributeValue("BB_OUTPUT_TYPE", outSub);
// MBTR : cadre initial du sous-probleme
Vec frameSub(N, 0.0);
for (size_t i = 0; i < N; ++i)
{
frameSub[i] = 0.5 * (localUB[i] - localLB[i]);
if (frameSub[i] <= 0.0)
throw std::invalid_argument(
"Cadre initial MBTR non positif");
}
p->setAttributeValue(
"INITIAL_FRAME_SIZE",
NOMAD::ArrayOfDouble(frameSub)
);
// MBTR : validation des parametres NOMAD internes
p->checkAndComply();

}
// ============================================================
// ETAT GLOBAL DE LA RECHERCHE CURVILIGNE
// ============================================================
//
// Inspiration FSP :
// gamma_d(alpha) = Proj_C(x + alpha * Delta * d)
//
// Ici, le critere de succes reste celui de NOMAD.
//
// alpha est commun a tous les candidats d'un meme appel
// USER_METHOD_SEARCH.
// ============================================================
static double g_alphaCurv = 1.0;
// Reduction apres echec de la User Search.
static constexpr double THETA_CURV = 0.5;
// Facteur d'augmentation apres succes.
//
// Pour commencer prudemment, on utilise une augmentation faible.
// Elle pourra etre ajustee ensuite en fonction du protocole FSP retenu.
static constexpr double TAU_CURV = 1.025;
// Borne inferieure sur alpha.
static constexpr double ALPHA_MIN_CURV = 1e-6;
// Borne superieure de securite.
static constexpr double ALPHA_MAX_CURV = 1.0;

// ============================================================
// PROJECTION DU POINT SUR C
//
// C contient ici les contraintes connues explicitement :
// les bornes SOLAR1.
//
// IMPORTANT :
// - on projette le POINT;
// - on ne projette pas la direction;
// - x6, indice 5, est entiere.
// ============================================================
static Vec projectCurvilinearPoint(const Vec& x)
{
// Dykstra sur l'intersection de trois ensembles convexes :
//
// B : bornes de MAXNRG_H1
// C3 : 2x1 - x3 <= 0
// C4 : x8 - x9 <= 0
//
// Indices C++ :
// C3 : 2x[0] - x[2] <= 0
// C4 : x[7] - x[8] <= 0
constexpr size_t MAX_DYKSTRA_SWEEPS = 1000;
constexpr double DYKSTRA_TOL = 1e-12;
Vec y(x);
// Vecteurs de correction de Dykstra.
Vec pBox(N, 0.0);
Vec pC3(N, 0.0);
Vec pC4(N, 0.0);
// --------------------------------------------------------
// Projection sur la boîte des bornes SOLAR1
// --------------------------------------------------------
auto projectBox = [](const Vec& z)
{
Vec projected(z);
for (size_t i = 0; i < N; ++i)
{
projected[i] =
std::max(LB[i], projected[i]);
if (std::isfinite(UB[i]))
{
projected[i] =
std::min(UB[i], projected[i]);
}
}
return projected;
};
// --------------------------------------------------------
// Projection sur C3 :
//
// 2x1 - x3 <= 0
//
// a = (2, 0, -1, 0, ..., 0)
// ||a||^2 = 5
// --------------------------------------------------------
auto projectC3 = [](const Vec& z)
{
Vec projected(z);
const double violation =
2.0 * projected[0] - projected[2];
if (violation > 0.0)
{
projected[0] -=
2.0 * violation / 5.0;
projected[2] +=
violation / 5.0;
}
return projected;
};
// --------------------------------------------------------
// Projection sur C4 :
//
// x8 - x9 <= 0
//
// a = (0, ..., 0, 1, -1)
// ||a||^2 = 2
// --------------------------------------------------------
auto projectC4 = [](const Vec& z)
{
Vec projected(z);
const double violation =
projected[7] - projected[8];
if (violation > 0.0)
{
projected[7] -=
violation / 2.0;
projected[8] +=
violation / 2.0;
}
return projected;
};
// --------------------------------------------------------
// Boucle de Dykstra
// --------------------------------------------------------
for (size_t sweep = 0;
sweep < MAX_DYKSTRA_SWEEPS;
++sweep)
{
const Vec yOld(y);
// ---------- Ensemble B : boîte ----------
Vec z(N);
for (size_t i = 0; i < N; ++i)
{
z[i] = y[i] + pBox[i];
}
Vec yNew = projectBox(z);
for (size_t i = 0; i < N; ++i)
{
pBox[i] = z[i] - yNew[i];
}
y = yNew;
// ---------- Ensemble C3 ----------
for (size_t i = 0; i < N; ++i)
{
z[i] = y[i] + pC3[i];
}
yNew = projectC3(z);
for (size_t i = 0; i < N; ++i)
{
pC3[i] = z[i] - yNew[i];
}
y = yNew;
// ---------- Ensemble C4 ----------
for (size_t i = 0; i < N; ++i)
{
z[i] = y[i] + pC4[i];
}
yNew = projectC4(z);
for (size_t i = 0; i < N; ++i)
{
pC4[i] = z[i] - yNew[i];
}
y = yNew;
// ---------- Critère d'arrêt ----------
double diffInf = 0.0;
double normInf = 0.0;
for (size_t i = 0; i < N; ++i)
{
diffInf = std::max(
diffInf,
std::abs(y[i] - yOld[i])
);
normInf = std::max(
normInf,
std::abs(yOld[i])
);
}
if (diffInf <=
DYKSTRA_TOL * (1.0 + normInf))
{
break;
}
}
// --------------------------------------------------------
// Variable entière x6
//
// x6 n'intervient ni dans C3 ni dans C4. Son arrondi ne
// peut donc pas réintroduire une violation linéaire.
// --------------------------------------------------------
y[INTEGER_INDEX] =
std::round(y[INTEGER_INDEX]);
y[INTEGER_INDEX] =
std::max(
LB[INTEGER_INDEX],
y[INTEGER_INDEX]
);
return y;
}

// ============================================================
// CALLBACK DE GENERATION
//
// USER_METHOD_SEARCH
//
// Pour l'iteration courante :
//
// alpha = alpha_k
//
// est FIXE pour tous les candidats.
//
// Les candidats sont :
//
// gamma_i(alpha_k)
// = Proj_C(
// x_k
// + alpha_k * Delta_k * d_i
// )
//
// Dans cette version FSP de reference :
//
// d_i in {+e_i, -e_i}
//
// soit 2N directions.
//
// NOMAD effectue ensuite les evaluations et decide du succes.
// ============================================================
bool userSearchCallbackFn(
const NOMAD::Step& step,
NOMAD::EvalPointSet& trialPoints)
{
auto mads =
dynamic_cast<const NOMAD::Mads>(
step.getRootAlgorithm()
);
if (nullptr == mads)
{
throw NOMAD::Exception(
__FILE__,
__LINE__,
"FSP curvilinear search: No Mads available."
);
}

// --------------------------------------------------------
// Barriere courante
// --------------------------------------------------------
auto barrier =
mads->getMegaIterationBarrier();
if (nullptr == barrier)
{
throw NOMAD::Exception(
__FILE__,
__LINE__,
"FSP curvilinear search: No barrier available."
);
}

// --------------------------------------------------------
// Centre courant
// --------------------------------------------------------
auto frameCenter =
barrier->getFirstPoint();
if (nullptr == frameCenter)
{
return false;
}

// --------------------------------------------------------
// Maillage MADS courant
// --------------------------------------------------------
auto mesh =
step.getIterationMesh();
if (nullptr == mesh)
{
throw NOMAD::Exception(
__FILE__,
__LINE__,
"FSP curvilinear search: No mesh available."
);
}

const NOMAD::ArrayOfDouble frameSize =
mesh->getDeltaFrameSize();

// --------------------------------------------------------
// Conversion du centre en Vec
// --------------------------------------------------------
Vec center(N);
for (size_t j = 0; j < N; ++j)
{
center[j] =
(frameCenter)[j].todouble();
}

// --------------------------------------------------------
// alpha_k est fige pour TOUT cet appel.
// --------------------------------------------------------
const double alpha =
g_alphaCurv;

trialPoints.clear();
size_t generated = 0;
size_t rejectedCenter = 0;
size_t rejectedDuplicate = 0;

// ========================================================
// Ensemble de directions FSP :
//
// +e1, -e1, ..., +eN, -eN
//
// Tous utilisent le MEME alpha.
// ========================================================
for (size_t idir = 0;
idir < N;
++idir)
{
for (int sign = 1;
sign >= -1;
sign -= 2)
{
// ------------------------------------------------
// x + alpha * Delta * d
//
// Ici d = +/- e_idir
// ------------------------------------------------
Vec trial = center;

trial[idir] +=
alpha
frameSize[idir].todouble()
static_cast<double>(sign);
// ------------------------------------------------
// Projection DU POINT
// ------------------------------------------------
const Vec projected =
projectCurvilinearPoint(trial);

// ------------------------------------------------
// Rejeter projection = centre
// ------------------------------------------------
double distanceCenter = 0.0;
for (size_t j = 0;
j < N;
++j)
{
distanceCenter +=
std::abs(
projected[j]
center[j]
);
}
if (distanceCenter <= 1e-12)
{
++rejectedCenter;
continue;
}

// ------------------------------------------------
// EvalPoint NOMAD
// ------------------------------------------------
NOMAD::EvalPoint ep(N);
for (size_t j = 0;
j < N;
++j)
{
ep[j] =
projected[j];
}

// EvalPointSet elimine egalement certains doublons.
const auto before =
trialPoints.size();
trialPoints.insert(ep);
if (trialPoints.size() == before)
{
++rejectedDuplicate;
continue;
}
