#include <fdaPDE/core.h>
#include <gtest/gtest.h>   // testing framework

#include <cstddef>
using fdapde::core::advection;
using fdapde::core::diffusion;
using fdapde::core::laplacian;
using fdapde::core::bilaplacian;
using fdapde::core::fem_order;
using fdapde::core::FEM;
using fdapde::core::Grid; 
using fdapde::core::Triangulation;
using fdapde::core::SPLINE;
using fdapde::core::spline_order;
using fdapde::core::PDE;
using fdapde::core::DiscretizedMatrixField;
using fdapde::core::DiscretizedVectorField;

#include "../../fdaPDE/models/sampling_design.h"
#include "../../fdaPDE/models/regression/strpde.h"
#include "../../fdaPDE/models/regression/srpde.h"
#include "../../fdaPDE/models/regression/qsrpde.h"
using fdapde::models::STRPDE;
using fdapde::models::SRPDE;
using fdapde::models::QSRPDE;
using fdapde::models::SpaceTimeSeparable;
using fdapde::models::SpaceTimeParabolic;

#include "../../fdaPDE/models/regression/gcv.h"
using fdapde::models::ExactEDF;
using fdapde::models::GCV;
using fdapde::models::StochasticEDF;
using fdapde::models::Sampling;
using fdapde::models::not_nan;

#include "utils/constants.h"
#include "utils/mesh_loader.h"
#include "utils/utils.h"
using fdapde::testing::almost_equal;
using fdapde::testing::MeshLoader;
using fdapde::testing::read_mtx;
using fdapde::testing::read_csv;



double my_pinball_loss(double x, double alpha) { return 0.5 * std::abs(x) + (alpha - 0.5) * x; }   // non-smoothed pinball


// // Define split function 
// std::pair<BinaryVector<Dynamic>, BinaryVector<Dynamic>> my_split(const DVector<double>& data_vector, int i, unsigned int K) {
    
//     int n = data_vector.size();                    // number of data points
//     int m = std::floor(n / K);                     // number of data per fold

//     // create test-train index sets, as function of test fold i
//     BinaryVector<Dynamic> test_mask(n);
//     BinaryVector<Dynamic> train_mask(n);
//     for (int j = 0; j < n; ++j) {
//         if (j >= m * i && j < m * (i + 1)) {
//             test_mask.set(j);
//         } else {
//             train_mask.set(j);
//         }
//     }
//     return std::make_pair(train_mask, test_mask);
// }

// DVector<double> my_unroll(const DMatrix<double>& mat) {

//     size_t n = mat.rows();
//     size_t m = mat.cols();
//     DVector<double> result(n * m);

//     size_t index = 0;
//     for (size_t j = 0; j < m; ++j) {  // Iterate over columns
//         for (size_t i = 0; i < n; ++i) {  // Iterate over rows
//             result(index++) = mat(i, j);
//         }
//     }
//     return result;
// }


// std::string trim(const std::string &str) {
//     std::string result = str;
//     result.erase(result.begin(), std::find_if(result.begin(), result.end(), [](unsigned char ch) {
//         return !std::isspace(ch);
//     }));
//     result.erase(std::find_if(result.rbegin(), result.rend(), [](unsigned char ch) {
//         return !std::isspace(ch);
//     }).base(), result.end());
//     return result;
// }

// // Function to remove quotes from the start and end of the string
// std::string remove_quotes(const std::string &str) {
//     std::string result = str;
//     if (!result.empty() && result.front() == '"' && result.back() == '"') {
//         result = result.substr(1, result.size() - 2);  // Remove the first and last character (quotes)
//     }
//     return result;
// }

// // Check for "NA" or other missing value representations
// bool is_missing_value(const std::string &str) {
//     std::string cleaned_str = trim(str);
//     return cleaned_str == "NA" || cleaned_str.empty();  // Consider NA or empty string as missing value
// }

// template<typename M>
// M load_csv(const std::string& path) {
//     using namespace Eigen;

//     std::ifstream indata;
//     indata.open(path);

//     if (!indata) {
//         throw std::runtime_error("Error opening file: " + path);
//     }

//     std::string line;
//     std::vector<double> values;
//     uint rows = 0;
//     uint cols = 0;

//     while (std::getline(indata, line)) {
//         std::stringstream lineStream(line);
//         std::string cell;
//         uint currentCols = 0;
        
//         while (std::getline(lineStream, cell, ',')) {
//             cell = trim(cell);  // Trim spaces
//             cell = remove_quotes(cell);  // Remove quotes if any

//             if (is_missing_value(cell)) {
//                 // Handle missing value, here we store NaN for missing data
//                 values.push_back(std::numeric_limits<double>::quiet_NaN());
//             } else {
//                 try {
//                     //std::cerr << "Attempting to convert: " << '"' << cell << '"' << std::endl; // Debugging
//                     values.push_back(std::stod(cell));  // Convert string to double
//                 } catch (const std::invalid_argument& e) {
//                     std::cerr << "Invalid argument while converting to double: " << cell << std::endl;
//                     throw;
//                 } catch (const std::out_of_range& e) {
//                     std::cerr << "Out of range exception while converting to double: " << cell << std::endl;
//                     throw;
//                 }
//             }
//             ++currentCols;
//         }
//         if (cols == 0) {
//             cols = currentCols;
//         } else if (cols != currentCols) {
//             std::cerr << "Column mismatch found in row " << rows << std::endl;
//             throw std::runtime_error("CSV file has inconsistent columns.");
//         }
//         ++rows;
//     }

//     return Map<const Matrix<typename M::Scalar, M::RowsAtCompileTime, M::ColsAtCompileTime, RowMajor>>(
//         values.data(), rows, cols);
// }



using TrainTestPartition = std::pair<BinaryVector<Dynamic>, BinaryVector<Dynamic>>;
inline TrainTestPartition split(const BlockFrame<double, int>& data, int i, int n_folds) {
    int n = data.rows();          // number of data points
    int m = std::floor(n / n_folds);   // number of data per fold

    // create test-train index sets, as function of test fold i
    BinaryVector<Dynamic> test_mask(n);
    BinaryVector<Dynamic> train_mask(n);
    for (int j = 0; j < n; ++j) {
        if (j >= m * i && j < m * (i + 1)) {
            test_mask.set(j);
        } else {
            train_mask.set(j);
        }
    }
    return std::make_pair(train_mask, test_mask);
}

// // gcv time
// TEST(case_study_gcv, laplacian_parametric_samplingatlocations) {

//     const std::string eps_string = "1e-1";   // "1e-0.25" "0"  "1e+0" "1e+0.5" "1e+1" "1e+2"

//     std::string gcv_type = "stochastic";   // "exact" "stochastic"  ---> MODIFICA ANCHE GIU'!
//     std::size_t seed = 438172;
//     unsigned int MC_run = 100; 
//     const std::string num_months = "one_month";   // "one_month" "two_months"   
//     const std::string model_type = "parametric";  // "nonparametric" "parametric"
//     const std::string pde_type = "";        // "transport"
//     const std::string u_string = "1";               // value of u in case of transport
//     const std::string covariate_type = "dens.new_log.elev.original";
//     // const std::vector<std::string> covariate_type_vec = {"dens"};
//     const std::string mesh_type = "convex_hull";  // "square" "esagoni" "convex_hull"
//     const std::string pollutant = "NO2";
//     const bool return_smoothing = false ;    // metti exact gcv!! 

//     std::string est_type = "quantile";    // mean quantile
//     std::vector<double> alphas = {0.99}; //, 0.9, 0.95}; 

//     // Marco 
//     std::string path = "/mnt/c/Users/marco/OneDrive - Politecnico di Milano/Corsi/Magistrale/Anno_II_Semestre_II/Thesis_shared/case_study/ARPA/Lombardia"; 
//     std::string path_data = path + "/data/" + num_months + "/" + pollutant;  
//     std::string solutions_path; 

//     // // Ilenia 
//     // std::string path = "/mnt/c/Users/ileni/OneDrive - Politecnico di Milano/Thesis_shared/case_study/ARPA/Lombardia"; 
//     // std::string path_data = path + "/data/" + num_months + "/" + pollutant; 
//     // std::string solutions_path;

//     // for(std::string covariate_type : covariate_type_vec){

//     if(est_type == "mean"){
//         if(model_type == "nonparametric"){
//             solutions_path = path + "/results/STRPDE/" + num_months + "/" + model_type + "/" + mesh_type + "/" + pollutant;
//         } else{
//             solutions_path = path + "/results/STRPDE/" + num_months + "/" + model_type + "/" + mesh_type + "/" + pollutant + "/" + covariate_type;
//         }
//     }

//     if(est_type == "quantile"){
//         if(model_type == "nonparametric"){
//             if(pde_type == ""){
//                 solutions_path = path + "/results/QSTRPDE/" + num_months + "/" + model_type + "/" + mesh_type + "/" + pollutant;
//             }else{
//                 solutions_path = path + "/results/QSTRPDE/" + num_months + "/" + model_type + "/" + mesh_type + "/" + pollutant +
//                                  "/pde_" + pde_type + "/u_" + u_string ;
//             }
            
//         } else{
//             if(pde_type == ""){
//                 solutions_path = path + "/results/QSTRPDE/" + num_months + "/" + model_type + "/" + mesh_type + "/" + pollutant + "/" + covariate_type;
//             }else{
//                 solutions_path = path + "/results/QSTRPDE/" + num_months + "/" + model_type + "/" + mesh_type + "/" + pollutant + "/" + covariate_type +
//                                  "/pde_" + pde_type + "/u_" + u_string ;
//             }
//         }
//     }

//     std::cout << "Sol path = " << solutions_path << std::endl; 

//     // lambdas sequence 
//     std::vector<DVector<double>> lambdas_d_t; std::vector<double> lambdas_d; std::vector<double> lambdas_t;
//     std::vector<double> lambdas10_d; std::vector<double> lambdas10_t; std::vector<DVector<double>> lambdas10_d_t; 
//     std::vector<double> lambdas50_d; std::vector<double> lambdas50_t; std::vector<DVector<double>> lambdas50_d_t; 
//     std::vector<double> lambdas90_d; std::vector<double> lambdas90_t; std::vector<DVector<double>> lambdas90_d_t;
//     std::vector<double> lambdas95_d; std::vector<double> lambdas95_t; std::vector<DVector<double>> lambdas95_d_t; 
//     std::vector<double> lambdas99_d; std::vector<double> lambdas99_t; std::vector<DVector<double>> lambdas99_d_t; 

//     if(est_type == "mean"){
//         if(!return_smoothing){
//             for(double xs = -3.0; xs <= -1.0; xs += 0.1)
//                 lambdas_d.push_back(std::pow(10,xs));
//             for(double xt = -3.0; xt <= 1.0; xt += 2.0)
//                 lambdas_t.push_back(std::pow(10,xt));    

//         } else{
//             double lambda_S; double lambda_T;  
//             std::ifstream fileLambdaS_opt(solutions_path + "/lambda_s_opt.csv");
//             if(fileLambdaS_opt.is_open()){
//                 fileLambdaS_opt >> lambda_S; 
//                 fileLambdaS_opt.close();
//             }
//             lambdas_d.push_back(lambda_S); 

//             std::ifstream fileLambdaT_opt(solutions_path + "/lambda_t_opt.csv");
//             if(fileLambdaT_opt.is_open()){
//                 fileLambdaT_opt >> lambda_T; 
//                 fileLambdaT_opt.close();
//             }
//             lambdas_t.push_back(lambda_T); 
//         }


//         for(auto i = 0; i < lambdas_d.size(); ++i)
//             for(auto j = 0; j < lambdas_t.size(); ++j) 
//                 lambdas_d_t.push_back(SVector<2>(lambdas_d[i], lambdas_t[j]));
//     }

//     // define lambda sequence as matrix 
//     DMatrix<double> lambdas_mat;
//     lambdas_mat.resize(lambdas_d_t.size(), 2); 
//     for(auto i = 0; i < lambdas_mat.rows(); ++i){
//         lambdas_mat(i,0) = lambdas_d_t[0][i]; 
//         lambdas_mat(i,1) = lambdas_d_t[1][i]; 
//     }
//     if(return_smoothing && lambdas_d.size() > 1){
//         std::cout << "ERROR: you want S, but you are providing more lambdas" << std::endl; 
//     } 

//     if(est_type == "quantile"){

//         // 10% 
//         {
//             for(double xs = -8.5; xs <= -6.0; xs += 0.1)  
//                 lambdas10_d.push_back(std::pow(10,xs));   

//             for(double xt = -3.0; xt <= -2.0; xt += 2.0) 
//                 lambdas10_t.push_back(std::pow(10,xt));    

//             for(auto i = 0; i < lambdas10_d.size(); ++i)
//                 for(auto j = 0; j < lambdas10_t.size(); ++j) 
//                     lambdas10_d_t.push_back(SVector<2>(lambdas10_d[i], lambdas10_t[j]));
//         }
        
//         // 50% 
//         {
//             for(double xs = -6.0; xs <= -4.9; xs += 0.1)
//                 lambdas50_d.push_back(std::pow(10,xs));

//             for(double xt = -3.0; xt <= +1.0; xt += 2.0)  // con lambdaT=1e-3 la U è in (-6, -5)
//                 lambdas50_t.push_back(std::pow(10,xt));    

//             for(auto i = 0; i < lambdas50_d.size(); ++i)
//                 for(auto j = 0; j < lambdas50_t.size(); ++j) 
//                     lambdas50_d_t.push_back(SVector<2>(lambdas50_d[i], lambdas50_t[j]));
//         }

//         // 90% 
//         {
//             for(double xs = -8.5; xs <= -5.5; xs += 0.1)  // -6 
//                 lambdas90_d.push_back(std::pow(10,xs));   

//             for(double xt = -3.0; xt <= -1.0; xt += 2.0) // -1
//                 lambdas90_t.push_back(std::pow(10,xt));    

//             for(auto i = 0; i < lambdas90_d.size(); ++i)
//                 for(auto j = 0; j < lambdas90_t.size(); ++j) 
//                     lambdas90_d_t.push_back(SVector<2>(lambdas90_d[i], lambdas90_t[j]));
//         }

//         // 95% 
//         {
//             for(double xs = -9.0; xs <= -5.0; xs += 0.05)
//                 lambdas95_d.push_back(std::pow(10,xs));

//             for(double xt = -3.0; xt <= -2.0; xt += 2.0)
//                 lambdas95_t.push_back(std::pow(10,xt));    

//             for(auto i = 0; i < lambdas95_d.size(); ++i)
//                 for(auto j = 0; j < lambdas95_t.size(); ++j) 
//                     lambdas95_d_t.push_back(SVector<2>(lambdas95_d[i], lambdas95_t[j]));
//         }

//         // 99% 
//         {
//             for(double xs = -8.5; xs <= -6.0; xs += 0.1)    // -8.0; xs <= -5.9; xs += 0.1)  
//                 lambdas99_d.push_back(std::pow(10,xs));

//             for(double xt = -3.0; xt <= -2.0; xt += 2.0)
//                 lambdas99_t.push_back(std::pow(10,xt));    

//             for(auto i = 0; i < lambdas99_d.size(); ++i)
//                 for(auto j = 0; j < lambdas99_t.size(); ++j) 
//                     lambdas99_d_t.push_back(SVector<2>(lambdas99_d[i], lambdas99_t[j]));
//         }

//     }

//     // define lambda sequence as matrix 
//     // 10%
//     DMatrix<double> lambdas10_mat;
//     lambdas10_mat.resize(lambdas10_d_t.size(), 2); 
//     for(auto i = 0; i < lambdas10_mat.rows(); ++i){
//         lambdas10_mat(i,0) = lambdas10_d_t[i][0]; ;
//         lambdas10_mat(i,1) = lambdas10_d_t[i][1]; 
//     }
//     // 50%
//     DMatrix<double> lambdas50_mat;
//     lambdas50_mat.resize(lambdas50_d_t.size(), 2); 
//     for(auto i = 0; i < lambdas50_mat.rows(); ++i){
//         lambdas50_mat(i,0) = lambdas50_d_t[i][0]; 
//         lambdas50_mat(i,1) = lambdas50_d_t[i][1]; 
//     }
//     // 90%
//     DMatrix<double> lambdas90_mat;
//     lambdas90_mat.resize(lambdas90_d_t.size(), 2); 
//     for(auto i = 0; i < lambdas90_mat.rows(); ++i){
//         lambdas90_mat(i,0) = lambdas90_d_t[i][0]; 
//         lambdas90_mat(i,1) = lambdas90_d_t[i][1]; 
//     }
//     // 95%
//     DMatrix<double> lambdas95_mat;
//     lambdas95_mat.resize(lambdas95_d_t.size(), 2); 
//     for(auto i = 0; i < lambdas95_mat.rows(); ++i){
//         lambdas95_mat(i,0) = lambdas95_d_t[i][0]; 
//         lambdas95_mat(i,1) = lambdas95_d_t[i][1]; 
//     }
//     // 99%
//     DMatrix<double> lambdas99_mat;
//     lambdas99_mat.resize(lambdas99_d_t.size(), 2); 
//     for(auto i = 0; i < lambdas99_mat.rows(); ++i){
//         lambdas99_mat(i,0) = lambdas99_d_t[i][0]; 
//         lambdas99_mat(i,1) = lambdas99_d_t[i][1]; 
//     }

//     // define temporal domain
//     unsigned int M; double tf; 
//     if(num_months == "two_months"){
//         M = 30; 
//         tf = 61.0; 
//     }
//     if(num_months == "one_month"){
//         M = 11; 
//         tf = 22.0; 
//     }
//     std::string M_string = std::to_string(M);
//     Triangulation<1, 1> time_mesh(0, tf, M-1);
//     // define spatial domain and regularizing PDE
//     MeshLoader<Triangulation<2, 2>> domain("mesh_lombardia_" + mesh_type);

//     // import data and locs from files
//     DMatrix<double> y; DMatrix<double> space_locs; DMatrix<double> time_locs; DMatrix<double> X;  

//     y = read_csv<double>(path_data + "/y_rescale_NEW.csv");     // ATT MESSO NEW PER VEDERE IL PERIODO NUOVO (VERO !!)
//     time_locs = read_csv<double>(path_data + "/time_locs.csv"); 
//     space_locs = read_csv<double>(path_data + "/locs.csv");
//     if(model_type == "parametric")
//         X = read_csv<double>(path_data + "/X_" + covariate_type + ".csv");
    
//     // check dimensions
//     std::cout << "dim space loc " << space_locs.rows() << " " << space_locs.cols() << std::endl;
//     std::cout << "dim time loc " << time_locs.rows() << " " << time_locs.cols() << std::endl;
//     std::cout << "dim y " << y.rows() << " " << y.cols() << std::endl;
//     std::cout << "dim X " << X.rows() << " " << X.cols() << std::endl;

//     BlockFrame<double, int> df;
//     df.stack(OBSERVATIONS_BLK, y);
//     if(model_type == "parametric")
//         df.insert(DESIGN_MATRIX_BLK, X);
   
//     // define regularizing PDE in space 

//     // Laplacian
//     if(pde_type == "transport")
//         std::cout << "ATT You want to run a model with transport but you are using the Laplacian"; 

//     auto Ld = -laplacian<FEM>();
//     DMatrix<double> u = DMatrix<double>::Zero(domain.mesh.n_cells() * 3 * time_mesh.n_nodes(), 1);
//     PDE<Triangulation<2, 2>, decltype(Ld), DMatrix<double>, FEM, fem_order<1>> space_penalty(domain.mesh, Ld, u);

//     // // Laplacian + transport 
//     // if(pde_type == "")
//     //     std::cout << "ATT You want to run a model with only the Laplacian but you are using a PDE with transport"; 

//     // DMatrix<double, Eigen::RowMajor> b_data  = read_csv<double>(path_data + "/transport/b_" + u_string + "_opt.csv");  
    
//     // DMatrix<double> u = read_csv<double>(path_data + "/transport/u_" + u_string + "_opt.csv");
  
//     // //DMatrix<double> u = DMatrix<double>::Zero(domain.mesh.n_cells() * 3 * time_mesh.n_nodes(), 1);

//     // DiscretizedVectorField<2, 2> b(b_data);
//     // auto Ld = -laplacian<FEM>() + advection<FEM>(b);
//     // PDE<Triangulation<2, 2>, decltype(Ld), DMatrix<double>, FEM, fem_order<1>> space_penalty(domain.mesh, Ld, u);

//     // define regularizing PDE in time
//     auto Lt = -bilaplacian<SPLINE>();
//     PDE<Triangulation<1, 1>, decltype(Lt), DMatrix<double>, SPLINE, spline_order<3>> time_penalty(time_mesh, Lt);

//     std::cout << "-----------------------------GCV STARTS------------------------" << std::endl; 

//     if(est_type == "mean"){

//         STRPDE<SpaceTimeSeparable, fdapde::monolithic> model(space_penalty, time_penalty, Sampling::pointwise);
        
//         // set model's data
//         model.set_spatial_locations(space_locs);
//         model.set_temporal_locations(time_locs);
        
//         model.set_data(df);
//         model.init();

//         // define GCV function and grid of \lambda_D values

//         // stochastic
//         auto GCV = model.gcv<StochasticEDF>(MC_run, seed);
//         // // exact
//         // auto GCV = model.gcv<ExactEDF>();

           
//         // optimize GCV
//         Grid<fdapde::Dynamic> opt;
//         opt.optimize(GCV, lambdas_mat);
//         SVector<2> best_lambda = opt.optimum();

//         if(!return_smoothing){
//             // Save lambda sequence 
//         std::ofstream fileLambda_S_Seq(solutions_path + "/lambdas_S_seq.csv");
//         for(std::size_t i = 0; i < lambdas_d.size(); ++i) 
//             fileLambda_S_Seq << std::setprecision(16) << lambdas_d[i] << "\n"; 
//         fileLambda_S_Seq.close();

//         std::ofstream fileLambda_T_Seq(solutions_path + "/lambdas_T_seq.csv");
//         for(std::size_t i = 0; i < lambdas_t.size(); ++i) 
//             fileLambda_T_Seq << std::setprecision(16) << lambdas_t[i] << "\n"; 
//         fileLambda_T_Seq.close();

//         // Save Lambda opt
//         std::ofstream fileLambdaoptS(solutions_path + "/lambda_s_opt.csv");
//         if(fileLambdaoptS.is_open()){
//             fileLambdaoptS << std::setprecision(16) << best_lambda[0];
//             fileLambdaoptS.close();
//         }
//         std::ofstream fileLambdaoptT(solutions_path + "/lambda_t_opt.csv");
//         if (fileLambdaoptT.is_open()){
//             fileLambdaoptT << std::setprecision(16) << best_lambda[1];
//             fileLambdaoptT.close();
//         }
//         // Save GCV scores
//         std::ofstream fileGCV_scores(solutions_path + "/gcv_scores.csv");
//         for(std::size_t i = 0; i < GCV.gcvs().size(); ++i) 
//             fileGCV_scores << std::setprecision(16) << GCV.gcvs()[i] << "\n"; 
//         fileGCV_scores.close();

//         // Save edfs
//         std::ofstream fileEDF(solutions_path + "/edfs.csv");
//         for(std::size_t i = 0; i < GCV.edfs().size(); ++i) 
//             fileEDF << std::setprecision(16) << GCV.edfs()[i] << "\n"; 
//         fileEDF.close();

//         }
        

//         if(return_smoothing){
//             // Save S
//             DMatrix<double> computedS = GCV.S_get_gcv();
//             Eigen::saveMarket(computedS, solutions_path + "/S.mtx");
//         }

        


//     }

//     if(est_type == "quantile"){
        
//         for(double alpha : alphas){

//             unsigned int alpha_int = alpha*100; 
//             std::string alpha_string = std::to_string(alpha_int); 

//             std::cout << "----------------ALPHA = " << alpha_string << "----------------" << std::endl; 

//             QSRPDE<SpaceTimeSeparable> model(space_penalty, time_penalty, Sampling::pointwise, alpha);
    
//             // set model's data
//             model.set_spatial_locations(space_locs);
//             model.set_temporal_locations(time_locs);

//             if(eps_string == "1e+2"){
//                 model.set_eps_power(2.0); 
//             }
//             if(eps_string == "1e+1"){
//                 model.set_eps_power(1.0); 
//             }
//             if(eps_string == "1e+0.75"){
//                 model.set_eps_power(0.75); 
//             }
//             if(eps_string == "1e+0.5"){
//                 model.set_eps_power(0.5); 
//             }
//             if(eps_string == "1e+0"){
//                 model.set_eps_power(0.0); 
//             }
//             if(eps_string == "1e-1"){
//                 model.set_eps_power(-1.0); 
//             }
//             if(eps_string == "1e-0.5"){
//                 model.set_eps_power(-0.5); 
//             }
//             if(eps_string == "1e-0.25"){
//                 model.set_eps_power(-0.25); 
//             }
//             if(eps_string == "1e-1.5"){
//                 model.set_eps_power(-1.5); 
//             }
//             if(eps_string == "1e-2"){
//                 model.set_eps_power(-2.0); 
//             }
//             if(eps_string == "1e-3"){
//                 model.set_eps_power(-3.0); 
//             }
            
//             model.set_data(df);
//             model.init();

//             // define GCV function and grid of \lambda_D values

//             // stochastic
//             auto GCV = model.gcv<StochasticEDF>(MC_run, seed);
//             // // exact
//             // auto GCV = model.gcv<ExactEDF>();

//             DMatrix<double> lambdas_mat_quantile; 

//             if(alpha_string == "10"){
//                 lambdas_d = lambdas10_d; 
//                 lambdas_t = lambdas10_t;
//                 lambdas_d_t = lambdas10_d_t;
//                 lambdas_mat_quantile = lambdas10_mat; 
//             }

//             if(alpha_string == "50"){
//                 lambdas_d = lambdas50_d; 
//                 lambdas_t = lambdas50_t;
//                 lambdas_d_t = lambdas50_d_t;
//                 lambdas_mat_quantile = lambdas50_mat;
//             }
                 
//             if(alpha_string == "90"){
//                 lambdas_d = lambdas90_d; 
//                 lambdas_t = lambdas90_t;
//                 lambdas_d_t = lambdas90_d_t;
//                 lambdas_mat_quantile = lambdas90_mat;
//             }
                 
//             if(alpha_string == "95"){
//                 lambdas_d = lambdas95_d; 
//                 lambdas_t = lambdas95_t;
//                 lambdas_d_t = lambdas95_d_t;
//                 lambdas_mat_quantile = lambdas95_mat;
//             }

//             if(alpha_string == "99"){
//                 lambdas_d = lambdas99_d; 
//                 lambdas_t = lambdas99_t;
//                 lambdas_d_t = lambdas99_d_t;
//                 lambdas_mat_quantile = lambdas99_mat;
//             }


//             // optimize GCV
//             Grid<fdapde::Dynamic> opt;

//             std::cout << "Start optimize" << std::endl ; 
//             opt.optimize(GCV, lambdas_mat_quantile);
//             std::cout << "End optimize" << std::endl ; 
//             SVector<2> best_lambda = opt.optimum();

//             // Save lambda sequences 
//             std::ofstream fileLambda_S_Seq(solutions_path + "/alpha_" + alpha_string  + "/eps_" + eps_string + "/lambdas_S_seq.csv");
//             for(std::size_t i = 0; i < lambdas_d.size(); ++i) 
//                 fileLambda_S_Seq << std::setprecision(16) << lambdas_d[i] << "\n"; 
//             fileLambda_S_Seq.close();
//             for(std::size_t i = 0; i < lambdas_t.size(); ++i) 
//                 std::cout << lambdas_t[i] << "\n"; 
//             std::ofstream fileLambda_T_Seq(solutions_path + "/alpha_" + alpha_string  + "/eps_" + eps_string + "/lambdas_T_seq.csv");
//             for(std::size_t i = 0; i < lambdas_t.size(); ++i) 
//                 fileLambda_T_Seq << std::setprecision(16) << lambdas_t[i] << "\n"; 
//             fileLambda_T_Seq.close();

//             // Save Lambda opt
//             std::cout << "best_lambda[0] = " << best_lambda[0] << std::endl ; 
//             std::ofstream fileLambdaoptS(solutions_path + "/alpha_" + alpha_string  + "/eps_" + eps_string + "/lambda_s_opt.csv");
//             if(fileLambdaoptS.is_open()){
//                 fileLambdaoptS << std::setprecision(16) << best_lambda[0];
//                 fileLambdaoptS.close();
//             }

//             std::ofstream fileLambdaoptT(solutions_path + "/alpha_" + alpha_string  + "/eps_" + eps_string + "/lambda_t_opt.csv");
//             if (fileLambdaoptT.is_open()){
//                 fileLambdaoptT << std::setprecision(16) << best_lambda[1];
//                 fileLambdaoptT.close();
//             }
//             // Save GCV scores
//             std::ofstream fileGCV_scores(solutions_path + "/alpha_" + alpha_string  + "/eps_" + eps_string + "/gcv_scores.csv");
//             for(std::size_t i = 0; i < GCV.gcvs().size(); ++i){
//                 fileGCV_scores << std::setprecision(16) << std::sqrt(GCV.gcvs()[i]) << "\n"; 
//                 std::cout << "----- " << std::sqrt(GCV.gcvs()[i]) << std::endl ; 
//             }    
//             fileGCV_scores.close();

//             // // Save edfs
//             // std::ofstream fileEDF(solutions_path + "/alpha_" + alpha_string  + "/eps_" + eps_string + "/edfs.csv");
//             // for(std::size_t i = 0; i < GCV.edfs().size(); ++i) 
//             //     fileEDF << std::setprecision(16) << GCV.edfs()[i] << "\n"; 
//             // fileEDF.close();  
//             // // Save gcv numerator
//             // std::ofstream fileGCVnum(solutions_path + "/alpha_" + alpha_string  + "/eps_" + eps_string + "/gcv_num.csv");
//             // for(std::size_t i = 0; i < GCV.gcvs().size(); ++i) 
//             //     fileGCVnum << std::setprecision(16) << std::sqrt(GCV.gcvs()[i]*model.n_obs()) << "\n"; 
//             // fileGCVnum.close();

//         }

//     }


// // }     

// }


// // run time
// TEST(case_study_run, laplacian_nonparametric_samplingatlocations_timelocations_separable_monolithic_missingdata) {

//     const std::string eps_string = "1e-1";   // "0" "1e+0" "1e+1"

//     std::string est_type = "quantile";    // mean quantile
//     std::vector<double> alphas = {0.99}; // {0.5, 0.90, 0.95}; 
//     std::string correct = "" ; // "" -> "_corrected" if you want to take the corrected lambdas

//     const std::string num_months = "one_month";   // "one_month" "two_months"
//     const std::string model_type = "parametric";  // "nonparametric" "parametric"
//     const std::string pde_type = "";        // "transport"
//     const std::string u_string = "1";               // value of u in case of transport
//     const std::string covariate_type = "dens.new_log.elev.original";
//     bool force_lambda = false ;   // ATT: cambia path di salvataggio 
//     // const std::vector<std::string> covariate_type_vec = {"rain_wind_radiation_dens", "wind_radiation_dens", "radiation_dens", "dens"};
//     const std::string mesh_type = "convex_hull";  // "square" "esagoni" "convex_hull"
//     const std::string pollutant = "NO2"; 

//     // Marco 
//     std::string path = "/mnt/c/Users/marco/OneDrive - Politecnico di Milano/Corsi/Magistrale/Anno_II_Semestre_II/Thesis_shared/case_study/ARPA/Lombardia"; 
//     std::string path_data = path + "/data/" + num_months + "/" + pollutant; 
//     std::string solutions_path; 

//     // // Ilenia 
//     // std::string path = "/mnt/c/Users/ileni/OneDrive - Politecnico di Milano/Thesis_shared/case_study/ARPA/Lombardia"; 
//     // std::string path_data = path + "/data/" + num_months + "/" + pollutant; 
//     // std::string solutions_path;

//     // for(std::string covariate_type : covariate_type_vec){

//     if(est_type == "mean"){
//         if(model_type == "nonparametric"){
//             solutions_path = path + "/results/STRPDE/" + num_months + "/" + model_type + "/" + mesh_type + "/" + pollutant;
//         } else{
//             solutions_path = path + "/results/STRPDE/" + num_months + "/" + model_type + "/" + mesh_type + "/" + pollutant + "/" + covariate_type;
//         }
//     }
        
//     if(est_type == "quantile"){
//         if(model_type == "nonparametric"){
//             if(pde_type == ""){
//                 solutions_path = path + "/results/QSTRPDE/" + num_months + "/" + model_type + "/" + mesh_type + "/" + pollutant;
//             }else{
//                 solutions_path = path + "/results/QSTRPDE/" + num_months + "/" + model_type + "/" + mesh_type + "/" + pollutant +
//                                  "/pde_" + pde_type + "/u_" + u_string ;
//             }
            
//         } else{
//             if(pde_type == ""){
//                 solutions_path = path + "/results/QSTRPDE/" + num_months + "/" + model_type + "/" + mesh_type + "/" + pollutant + "/" + covariate_type;
//             }else{
//                 solutions_path = path + "/results/QSTRPDE/" + num_months + "/" + model_type + "/" + mesh_type + "/" + pollutant + "/" + covariate_type +
//                                  "/pde_" + pde_type + "/u_" + u_string ;
//             }
//         }
//     }



//     // define temporal domain
//     unsigned int M; double tf; 
//     if(num_months == "two_months"){
//         M = 30; 
//         tf = 61.0; 
//     }
//     if(num_months == "one_month"){
//         M = 11; 
//         tf = 22.0; 
//     }
//     std::string M_string = std::to_string(M);
//     Triangulation<1, 1> time_mesh(0, tf, M-1);
//     // define spatial domain and regularizing PDE
//     MeshLoader<Triangulation<2, 2>> domain("mesh_lombardia_" + mesh_type);

//     // import data and locs from files
//     DMatrix<double> y; DMatrix<double> space_locs; DMatrix<double> time_locs; DMatrix<double> X; 

//     y = read_csv<double>(path_data + "/y_rescale_NEW.csv");     // ATT  MESSO NEW (DATI NUOVI, PERIODO VERO9)
//     time_locs = read_csv<double>(path_data + "/time_locs.csv"); 
//     space_locs = read_csv<double>(path_data + "/locs.csv");
//     if(model_type == "parametric")
//         X = read_csv<double>(path_data + "/X_" + covariate_type + ".csv");
    
//     // check dimensions
//     std::cout << "dim space loc " << space_locs.rows() << " " << space_locs.cols() << std::endl;
//     std::cout << "dim time loc " << time_locs.rows() << " " << time_locs.cols() << std::endl;
//     std::cout << "dim y " << y.rows() << " " << y.cols() << std::endl;
//     std::cout << "dim X " << X.rows() << " " << X.cols() << std::endl;

//     BlockFrame<double, int> df;
//     df.stack(OBSERVATIONS_BLK, y);
//     if(model_type == "parametric")
//         df.insert(DESIGN_MATRIX_BLK, X);
   
//     // define regularizing PDE in space 

//     // Laplacian
//     if(pde_type == "transport")
//         std::cout << "ATT You want to run a model with transport but you are using the Laplacian"; 

//     auto Ld = -laplacian<FEM>();
//     DMatrix<double> u = DMatrix<double>::Zero(domain.mesh.n_cells() * 3 * time_mesh.n_nodes(), 1);
//     PDE<Triangulation<2, 2>, decltype(Ld), DMatrix<double>, FEM, fem_order<1>> space_penalty(domain.mesh, Ld, u);

//     // // Laplacian + transport 
//     // if(pde_type == "")
//     //     std::cout << "ATT You want to run a model with only the Laplacian but you are using a PDE with transport"; 

//     // DMatrix<double, Eigen::RowMajor> b_data  = read_csv<double>(path_data + "/transport/b_" + u_string + "_opt.csv");  
    
//     // DMatrix<double> u = read_csv<double>(path_data + "/transport/u_" + u_string + "_opt.csv");
  
//     //DMatrix<double> u = DMatrix<double>::Zero(domain.mesh.n_cells() * 3 * time_mesh.n_nodes(), 1);

//     // DiscretizedVectorField<2, 2> b(b_data);
//     // auto Ld = -laplacian<FEM>() + advection<FEM>(b);
//     // PDE<Triangulation<2, 2>, decltype(Ld), DMatrix<double>, FEM, fem_order<1>> space_penalty(domain.mesh, Ld, u);

//     // define regularizing PDE in time
//     auto Lt = -bilaplacian<SPLINE>();
//     PDE<Triangulation<1, 1>, decltype(Lt), DMatrix<double>, SPLINE, spline_order<3>> time_penalty(time_mesh, Lt);



//     std::cout << "--------------------------------RUN STARTS--------------------------------" << std::endl; 
//     if(est_type == "mean"){

//         STRPDE<SpaceTimeSeparable, fdapde::monolithic> model(space_penalty, time_penalty, Sampling::pointwise);
    
//         // set model's data
//         model.set_spatial_locations(space_locs);
//         model.set_temporal_locations(time_locs);

//         // Read optima lambdas 
//         double lambda_T; double lambda_S; 
//         std::ifstream fileLambdaT_opt(solutions_path + "/lambda_t_opt.csv");
//         if(fileLambdaT_opt.is_open()){
//             fileLambdaT_opt >> lambda_T; 
//             fileLambdaT_opt.close();
//         }
//         std::ifstream fileLambdaS_opt(solutions_path + "/lambda_s_opt.csv");
//         if(fileLambdaS_opt.is_open()){
//             fileLambdaS_opt >> lambda_S; 
//             fileLambdaS_opt.close();
//         }

//         std::cout << "lambda S " << lambda_S << std::endl;
//         std::cout << "lambda T " << lambda_T << std::endl;

//         model.set_lambda_D(lambda_S);
//         model.set_lambda_T(lambda_T);
        
//         model.set_data(df);

//         model.init();
//         model.solve();

//         // Save C++ solution 
//         DMatrix<double> computedF = model.f();
//         const static Eigen::IOFormat CSVFormatf(Eigen::FullPrecision, Eigen::DontAlignCols, ", ", "\n");
//         std::ofstream filef(solutions_path + "/f.csv");
//         if (filef.is_open()){
//             filef << computedF.format(CSVFormatf);
//             filef.close();
//         }

//         DMatrix<double> computedFn = model.Psi(not_nan())*model.f();
//         const static Eigen::IOFormat CSVFormatfn(Eigen::FullPrecision, Eigen::DontAlignCols, ", ", "\n");
//         std::ofstream filefn(solutions_path + "/fn.csv");
//         if (filefn.is_open()){
//             filefn << computedFn.format(CSVFormatfn);
//             filefn.close();
//         }

//         if(model_type == "parametric"){
//             DMatrix<double> computedBeta = model.beta();
//             const static Eigen::IOFormat CSVFormatBeta(Eigen::FullPrecision, Eigen::DontAlignCols, ", ", "\n");
//             std::ofstream filebeta(solutions_path + "/beta.csv");
//             if (filebeta.is_open()){
//                 filebeta << computedBeta.format(CSVFormatBeta);
//                 filebeta.close();
//             }
//         }

//     }

//     if(est_type == "quantile"){
        
//         for(double alpha : alphas){

//             unsigned int alpha_int = alpha*100; 
//             std::string alpha_string = std::to_string(alpha_int); 

//             std::cout << "----------------ALPHA = " << alpha_string << "----------------" << std::endl; 

//             QSRPDE<SpaceTimeSeparable> model(space_penalty, time_penalty, Sampling::pointwise, alpha);
    
//             // set model's data
//             model.set_spatial_locations(space_locs);
//             model.set_temporal_locations(time_locs);

//             // Read optima lambdas 
//             double lambda_T; double lambda_S; 
//             std::ifstream fileLambdaT_opt(solutions_path + "/alpha_" + alpha_string + "/eps_" + eps_string + "/lambda_t_opt" + correct + ".csv");
//             if(fileLambdaT_opt.is_open()){
//                 fileLambdaT_opt >> lambda_T; 
//                 fileLambdaT_opt.close();
//             }
//             std::ifstream fileLambdaS_opt(solutions_path + "/alpha_" + alpha_string + "/eps_" + eps_string + "/lambda_s_opt" + correct + ".csv");
//             if(fileLambdaS_opt.is_open()){
//                 fileLambdaS_opt >> lambda_S; 
//                 fileLambdaS_opt.close();
//             }

//             if(force_lambda){
//                 lambda_S = std::pow(10, -7); 
//             }

//             std::cout << "lambda S " << lambda_S << std::endl;
//             std::cout << "lambda T " << lambda_T << std::endl;

//             model.set_lambda_D(lambda_S);
//             model.set_lambda_T(lambda_T);
            
//             model.set_data(df);

//             model.init();
//             model.solve();

//             // Save C++ solution 
//             DMatrix<double> computedF = model.f();
//             const static Eigen::IOFormat CSVFormatf(Eigen::FullPrecision, Eigen::DontAlignCols, ", ", "\n");
//             std::ofstream filef(solutions_path + "/alpha_" + alpha_string + "/eps_" + eps_string + "/f" + correct + "_bis.csv");
//             if (filef.is_open()){
//                 filef << computedF.format(CSVFormatf);
//                 filef.close();
//             }

//             DMatrix<double> computedFn = model.Psi(not_nan())*model.f();
//             const static Eigen::IOFormat CSVFormatfn(Eigen::FullPrecision, Eigen::DontAlignCols, ", ", "\n");
//             std::ofstream filefn(solutions_path + "/alpha_" + alpha_string + "/eps_" + eps_string + "/fn" + correct + "_bis.csv");
//             if (filefn.is_open()){
//                 filefn << computedFn.format(CSVFormatfn);
//                 filefn.close();
//             }

//             if(model_type == "parametric"){
//                 DMatrix<double> computedBeta = model.beta();
//                 const static Eigen::IOFormat CSVFormatBeta(Eigen::FullPrecision, Eigen::DontAlignCols, ", ", "\n");
//                 std::ofstream filebeta(solutions_path + "/alpha_" + alpha_string + "/eps_" + eps_string + "/beta" + correct + "_bis.csv");
//                 if (filebeta.is_open()){
//                     filebeta << computedBeta.format(CSVFormatBeta);
//                     filebeta.close();
//                 }
//             }


//         }

//     }        

// }


// run time x k-fold cross validation error 
TEST(case_study_run, CV_error_laplacian_nonparametric_samplingatlocations_timelocations_separable_monolithic_missingdata) {

    const std::string eps_string = "1e-1";   // "0" "1e+0" "1e+1"

    std::string est_type = "quantile";    // mean quantile
    std::vector<double> alphas = {0.99}; // {0.5, 0.90, 0.95}; 
    std::string correct = "" ; // "" -> "_corrected" if you want to take the corrected lambdas

    const std::string num_months = "one_month";   // "one_month" "two_months"
    const std::string model_type = "parametric";  // "nonparametric" "parametric"
    const std::string pde_type = "";        // "transport"
    const std::string u_string = "1";               // value of u in case of transport
    const std::string covariate_type = "dens.new_log.elev.original";
    bool force_lambda = false ;   // ATT: cambia path di salvataggio 
    // const std::vector<std::string> covariate_type_vec = {"rain_wind_radiation_dens", "wind_radiation_dens", "radiation_dens", "dens"};
    const std::string mesh_type = "convex_hull";  // "square" "esagoni" "convex_hull"
    const std::string pollutant = "NO2"; 

    // Marco 
    std::string path = "/mnt/c/Users/marco/OneDrive - Politecnico di Milano/Corsi/Magistrale/Anno_II_Semestre_II/Thesis_shared/case_study/ARPA/Lombardia"; 
    std::string path_data = path + "/data/" + num_months + "/" + pollutant; 
    std::string solutions_path; 

    // // Ilenia 
    // std::string path = "/mnt/c/Users/ileni/OneDrive - Politecnico di Milano/Thesis_shared/case_study/ARPA/Lombardia"; 
    // std::string path_data = path + "/data/" + num_months + "/" + pollutant; 
    // std::string solutions_path;

    // for(std::string covariate_type : covariate_type_vec){

    if(est_type == "mean"){
        if(model_type == "nonparametric"){
            solutions_path = path + "/results/STRPDE/" + num_months + "/" + model_type + "/" + mesh_type + "/" + pollutant;
        } else{
            solutions_path = path + "/results/STRPDE/" + num_months + "/" + model_type + "/" + mesh_type + "/" + pollutant + "/" + covariate_type;
        }
    }
        
    if(est_type == "quantile"){
        if(model_type == "nonparametric"){
            if(pde_type == ""){
                solutions_path = path + "/results/QSTRPDE/" + num_months + "/" + model_type + "/" + mesh_type + "/" + pollutant;
            }else{
                solutions_path = path + "/results/QSTRPDE/" + num_months + "/" + model_type + "/" + mesh_type + "/" + pollutant +
                                 "/pde_" + pde_type + "/u_" + u_string ;
            }
            
        } else{
            if(pde_type == ""){
                solutions_path = path + "/results/QSTRPDE/" + num_months + "/" + model_type + "/" + mesh_type + "/" + pollutant + "/" + covariate_type;
            }else{
                solutions_path = path + "/results/QSTRPDE/" + num_months + "/" + model_type + "/" + mesh_type + "/" + pollutant + "/" + covariate_type +
                                 "/pde_" + pde_type + "/u_" + u_string ;
            }
        }
    }



    // define temporal domain
    unsigned int M; double tf; 
    if(num_months == "two_months"){
        M = 30; 
        tf = 61.0; 
    }
    if(num_months == "one_month"){
        M = 11; 
        tf = 22.0; 
    }
    std::string M_string = std::to_string(M);
    Triangulation<1, 1> time_mesh(0, tf, M-1);
    // define spatial domain and regularizing PDE
    MeshLoader<Triangulation<2, 2>> domain("mesh_lombardia_" + mesh_type);

    // import data and locs from files
    DMatrix<double> y; DMatrix<double> space_locs; DMatrix<double> time_locs; DMatrix<double> X; 

    y = read_csv<double>(path_data + "/y_rescale_NEW.csv");     // ATT  MESSO NEW (DATI NUOVI, PERIODO VERO)
    time_locs = read_csv<double>(path_data + "/time_locs.csv"); 
    space_locs = read_csv<double>(path_data + "/locs.csv");
    if(model_type == "parametric")
        X = read_csv<double>(path_data + "/X_" + covariate_type + ".csv");
    
    // check dimensions
    std::cout << "dim space loc " << space_locs.rows() << " " << space_locs.cols() << std::endl;
    std::cout << "dim time loc " << time_locs.rows() << " " << time_locs.cols() << std::endl;
    std::cout << "dim y " << y.rows() << " " << y.cols() << std::endl;
    std::cout << "dim X " << X.rows() << " " << X.cols() << std::endl;

    BlockFrame<double, int> df;
    df.stack(OBSERVATIONS_BLK, y);
    if(model_type == "parametric")
        df.insert(DESIGN_MATRIX_BLK, X);
   
    // define regularizing PDE in space 

    // Laplacian
    if(pde_type == "transport")
        std::cout << "ATT You want to run a model with transport but you are using the Laplacian"; 

    auto Ld = -laplacian<FEM>();
    DMatrix<double> u = DMatrix<double>::Zero(domain.mesh.n_cells() * 3 * time_mesh.n_nodes(), 1);
    PDE<Triangulation<2, 2>, decltype(Ld), DMatrix<double>, FEM, fem_order<1>> space_penalty(domain.mesh, Ld, u);

    // // Laplacian + transport 
    // if(pde_type == "")
    //     std::cout << "ATT You want to run a model with only the Laplacian but you are using a PDE with transport"; 

    // DMatrix<double, Eigen::RowMajor> b_data  = read_csv<double>(path_data + "/transport/b_" + u_string + "_opt.csv");  
    
    // DMatrix<double> u = read_csv<double>(path_data + "/transport/u_" + u_string + "_opt.csv");
  
    //DMatrix<double> u = DMatrix<double>::Zero(domain.mesh.n_cells() * 3 * time_mesh.n_nodes(), 1);

    // DiscretizedVectorField<2, 2> b(b_data);
    // auto Ld = -laplacian<FEM>() + advection<FEM>(b);
    // PDE<Triangulation<2, 2>, decltype(Ld), DMatrix<double>, FEM, fem_order<1>> space_penalty(domain.mesh, Ld, u);

    // define regularizing PDE in time
    auto Lt = -bilaplacian<SPLINE>();
    PDE<Triangulation<1, 1>, decltype(Lt), DMatrix<double>, SPLINE, spline_order<3>> time_penalty(time_mesh, Lt);

    unsigned int n_total = y.rows()*y.cols();
    const unsigned int fold_size = 50; 
    const unsigned int n_fold = n_total / fold_size; // integer division
    std::cout << "n_fold = " << n_fold << std::endl;

    std::cout << "--------------------------------K-FOLD STARTS--------------------------------" << std::endl; 

    DMatrix<double> scores_pinball(n_fold, 1);
    DMatrix<double> scores_rmse(n_fold, 1);
    DMatrix<double> scores_rrmse(n_fold, 1);
    unsigned int idx = 0;
    for(double alpha : alphas){

        unsigned int alpha_int = alpha*100; 
        std::string alpha_string = std::to_string(alpha_int); 

        std::cout << "----------------ALPHA = " << alpha_string << "----------------" << std::endl; 


        // Read optima lambdas 
        double lambda_T; double lambda_S; 
        std::ifstream fileLambdaT_opt(solutions_path + "/alpha_" + alpha_string + "/eps_" + eps_string + "/lambda_t_opt" + correct + ".csv");
        if(fileLambdaT_opt.is_open()){
            fileLambdaT_opt >> lambda_T; 
            fileLambdaT_opt.close();
        }
        std::ifstream fileLambdaS_opt(solutions_path + "/alpha_" + alpha_string + "/eps_" + eps_string + "/lambda_s_opt" + correct + ".csv");
        if(fileLambdaS_opt.is_open()){
            fileLambdaS_opt >> lambda_S; 
            fileLambdaS_opt.close();
        }

        if(force_lambda){
            lambda_S = std::pow(10, -7); 
        }

        std::cout << "lambda S " << lambda_S << std::endl;
        std::cout << "lambda T " << lambda_T << std::endl;


        QSRPDE<SpaceTimeSeparable> model_global(space_penalty, time_penalty, Sampling::pointwise, alpha);  // for Psi evaluation 
        // set for global 
        model_global.set_lambda_D(lambda_S);
        model_global.set_lambda_T(lambda_T);
        model_global.set_spatial_locations(space_locs);
        model_global.set_temporal_locations(time_locs);
        
        model_global.set_data(df);
        model_global.init(); 
        

        // DMatrix<double> CV_Error; 
        // CV_Error.resize(n_fold, 1);

        for(int fold = 0; fold < n_fold; ++fold){ 

            std::cout << "####### fold: " << fold+1 << "######" << std::endl;
        
            std::string data_path = solutions_path + "/alpha_" + alpha_string + "/eps_" + eps_string + "/CV";

	        DMatrix<double> y_train = read_csv<double>(data_path + "/y_train_fold" + std::to_string(fold+1) + ".csv");
	        DMatrix<int> idxs_test  = read_csv<int>(data_path + "/test_idxs_fold" + std::to_string(fold+1) + ".csv");
            
	        // define train set
            BlockFrame<double, int> df_train;
            df_train.stack(OBSERVATIONS_BLK, y_train);
            df_train.insert(DESIGN_MATRIX_BLK, X);

            // define model
            QSRPDE<SpaceTimeSeparable> model_train(space_penalty, time_penalty, Sampling::pointwise, alpha);

            model_train.set_spatial_locations(space_locs);
            model_train.set_temporal_locations(time_locs);
            // std::cout << "Set data train " << std::endl ;
            model_train.set_data(df_train);
            model_train.set_lambda_D(lambda_S);
            model_train.set_lambda_T(lambda_T);

            model_train.init();
            model_train.solve();


           // compute error on test set
           double score_pinball = 0;
           double score_rmse = 0;
           double score_rrmse = 0;
           std::size_t test_size = idxs_test.size();   // cardinality of test set
           std::cout << "Test size = " << std::to_string(test_size) << std::endl; 

           for (std::size_t i = 0, sz = test_size; i < sz; ++i) {

                std::size_t id = idxs_test(i,0);

                double f_hat = model_global.Psi(not_nan()).row(id) * model_train.f();

                double hat_y = f_hat + model_global.X().row(id) * model_train.beta(); 

                // extract data test from data
                double y_test = model_global.y()(id, 0);

                score_pinball += my_pinball_loss(y_test - hat_y, alpha); 
                score_rmse += std::pow(y_test - hat_y, 2);
                score_rrmse +=  std::pow((y_test - hat_y)/y_test, 2);

           }
           scores_pinball(fold,0) = score_pinball / test_size;  
           std::cout << "score_pinball =" << scores_pinball(fold,0) << std::endl; 

           scores_rmse(fold,0) = std::sqrt(score_rmse / test_size);  
           std::cout << "score_rmse =" << scores_rmse(fold,0) << std::endl; 

           scores_rrmse(fold,0) = std::sqrt(score_rrmse / test_size);  
           std::cout << "score_rrmse =" << scores_rrmse(fold,0) << std::endl; 


            // // shuffle

            // // NOTA: in space-time non posso fare model.set_spatial_locations(model.locs().shuffle(seed_)); e 
            // // model.set_temporal_locations(time_locs.shuffle(seed_));
            // // perchè anche se stesso seed, le lunghezze dei vettori sono diverse quindi farebbe un diverso shuffle.
            // // Quindi faccio prima shuffle su space_locs, poi su time_locs, e poi per y l'ordinamento sarà il prodotto cartesiano dei due
            
            // // store room 
            // DMatrix<double> space_locs_shuffle;
            // DMatrix<double> time_locs_shuffle;
            // DMatrix<double> y_shuffle; DMatrix<double> X_shuffle;

            // space_locs_shuffle.resize(model.n_spatial_locs(), 2);
            // time_locs_shuffle.resize(model.n_temporal_locs(), 1);
            // y_shuffle.resize(model.n_spatial_locs(), model.n_temporal_locs());
            // X_shuffle.resize(model.n_locs(), model.X().cols());

                
            // // // generate random permutation for space locs shuffle
            // // auto rng_space_locs = std::default_random_engine(39592+fold);
            // // std::vector<int> indexes_space_locs;
            // // indexes_space_locs.resize(model.n_spatial_locs());
            // // std::iota(indexes_space_locs.begin(), indexes_space_locs.end(), 0);
            // // std::shuffle(std::begin(indexes_space_locs), std::end(indexes_space_locs), rng_space_locs);

            // // for(int i = 0; i < model.n_spatial_locs(); i++) {
            // //     space_locs_shuffle(i,0) = space_locs(indexes_space_locs[i],0);
            // //     space_locs_shuffle(i,1) = space_locs(indexes_space_locs[i],1);
            // // }


            // // // generate random permutation for time locs shuffle
            // // auto rng_time_locs = std::default_random_engine(683952+fold);
            // // std::vector<int> indexes_time_locs;
            // // indexes_time_locs.resize(model.n_temporal_locs());
            // // std::iota(indexes_time_locs.begin(), indexes_time_locs.end(), 0);
            // // std::shuffle(std::begin(indexes_time_locs), std::end(indexes_time_locs), rng_time_locs);

            // // for(int i = 0; i < model.n_temporal_locs(); i++) {
            // //     time_locs_shuffle(i,0) = time_locs(indexes_time_locs[i],0);
            // // }


            // // // generate random permutation for y shuffle accordingly to the previous ones 
            // // for(int j=0; j<model.n_temporal_locs(); ++j){
            // //     for(int i=0; i<model.n_spatial_locs(); ++i){                    
            // //         y_shuffle(i, j) = y(indexes_space_locs[i], indexes_time_locs[j]);
            // //     }    
            // // }

            // // std::cout << "dim y_shuffle = " << y_shuffle.rows() << ";" << y_shuffle.cols() << std::endl;
            // // std::cout << "dim space_locs_shuffle = " << space_locs_shuffle.rows() << " , " << space_locs_shuffle.cols() << std::endl;


            // // if(model_type == "parametric"){
            // //     for(int k=0; k<model.X().cols();++k){
            // //         for(int j=0; j<model.n_temporal_locs(); ++j){
            // //             for(int i=0; i<model.n_spatial_locs(); ++i){                    
            // //                 X_shuffle(j*model.n_temporal_locs()+i, k) = model.X()(indexes_time_locs[j]*model.n_temporal_locs()+indexes_space_locs[i], k);
            // //             }    
            // //         }
            // //     }
    
            // //     df_shuffle.insert(DESIGN_MATRIX_BLK, X_shuffle);
            // // }


            // // read shuffled data
            // std::cout << solutions_path + "/alpha_" + alpha_string + "/eps_" + eps_string + "/CV/locs_shuffle_fold_" + std::to_string(fold+1) + ".csv" << std::endl; 
            
            // space_locs_shuffle = load_csv<DMatrix<double>>(solutions_path + "/alpha_" + alpha_string + "/eps_" + eps_string + "/CV/locs_shuffle_fold_" + std::to_string(fold+1) + ".csv");
            // time_locs_shuffle = load_csv<DMatrix<double>>(solutions_path + "/alpha_" + alpha_string + "/eps_" + eps_string + "/CV/timelocs_shuffle_fold_" + std::to_string(fold+1) + ".csv");
            // y_shuffle = load_csv<DMatrix<double>>(solutions_path + "/alpha_" + alpha_string + "/eps_" + eps_string + "/CV/y_shuffle_fold_" + std::to_string(fold+1) + ".csv");
            // if(model_type == "parametric"){
            //     X_shuffle = load_csv<DMatrix<double>>(solutions_path + "/alpha_" + alpha_string + "/eps_" + eps_string + "/CV/X_shuffle_fold_" + std::to_string(fold+1) + ".csv");
            // }

            // std::cout << "dim y_shuffle = " << y_shuffle.rows() << ";" << y_shuffle.cols() << std::endl;
            // std::cout << "dim space_locs_shuffle = " << space_locs_shuffle.rows() << " , " << space_locs_shuffle.cols() << std::endl;
            // std::cout << "dim time_locs_shuffle = " << time_locs_shuffle.rows() << " , " << time_locs_shuffle.cols() << std::endl;
            // std::cout << "dim X_shuffle = " << X_shuffle.rows() << " , " << X_shuffle.cols() << std::endl;

            // // check max-inf shuffle data
            // std::cout << "max y_shuffle: " << y_shuffle.maxCoeff() << std::endl;
            // std::cout << "max space_locs_shuffle: " << space_locs_shuffle.maxCoeff() << std::endl;
            // std::cout << "max time_locs_shuffle: " << time_locs_shuffle.maxCoeff() << std::endl;
            // std::cout << "max X_shuffle: " << X_shuffle.maxCoeff() << std::endl;
            // std::cout << "-----------" << std::endl;
            // std::cout << "min y_shuffle: " << y_shuffle.minCoeff() << std::endl;
            // std::cout << "min space_locs_shuffle: " << space_locs_shuffle.minCoeff() << std::endl;
            // std::cout << "min time_locs_shuffle: " << time_locs_shuffle.minCoeff() << std::endl;
            // std::cout << "min X_shuffle: " << X_shuffle.minCoeff() << std::endl;


            // // set the shuffled data
            // BlockFrame<double, int> df_shuffle;
            // df_shuffle.stack(OBSERVATIONS_BLK, y_shuffle);  // ATT stack for space-time models
            // if(model_type == "parametric"){
            //     df_shuffle.insert(DESIGN_MATRIX_BLK, X_shuffle);
            // }

            // // train-test split
            // DVector<double> y_shuffle_vector;
            // y_shuffle_vector = my_unroll(y_shuffle);
            
            // std::pair<BinaryVector<Dynamic>, BinaryVector<Dynamic>> partition_mask = my_split(y_shuffle_vector, fold, n_fold);   // indexes partition 

            // std::vector<int> selected_indices_train;   // they are global indices, i.e da 1 a n*m
            // for(size_t i = 0; i < partition_mask.first.size(); ++i){
            //     if (partition_mask.first[i] == 1) {
            //         selected_indices_train.push_back(i);
            //     }
            // }
            // std::vector<int> selected_indices_test;   // they are global indices, i.e da 1 a n*m
            // for(size_t i = 0; i < partition_mask.second.size(); ++i){
            //     if (partition_mask.second[i] == 1) {
            //         selected_indices_test.push_back(i);
            //     }
            // }

            // unsigned int n_train = selected_indices_train.size(); 
            // unsigned int n_test = selected_indices_test.size();

            // std::cout << "n_train: " << n_train << std::endl;
            // std::cout << "n_test: " << n_test << std::endl;


            // // set shuffle data 
            // model.set_data(df_shuffle);
            // model.set_temporal_locations(time_locs_shuffle); 
            // model.set_spatial_locations(space_locs_shuffle); 


            // model.set_lambda_D(lambda_S);
            // model.set_lambda_T(lambda_T);

            // // set test mask 
            // model.set_mask(partition_mask.second);   // discard test set from training phase
            // model.init();
            // model.solve();

            // // auto not_missing = ~model_global.nan_mask();   // ATT: le osservazioni missing vanno lette dal modello globale, ma l'ordinamento e' diverso perche' c'e' stato lo shuffle!!
            // // quindi vanno lette anche queste da R !
            // DMatrix<double> missing;
            // missing.resize(model.n_locs(),1);
            // missing = load_csv<DMatrix<double>>(solutions_path + "/alpha_" + alpha_string + "/eps_" + eps_string + "/CV/missing_idxs_shuffle_" + std::to_string(fold+1) + ".csv");
            // // convert into not missing, and use the correct type
            // BinaryVector<fdapde::Dynamic> not_missing(missing.rows()); 
            // for(int i=0; i<missing.rows(); ++i){
            //     if(missing(i,0)==0){
            //         not_missing.set(i); 
            //     } 
            // }   
            // // check not_missing
            // std::cout << "not_missing size: " << not_missing.size() << std::endl;
            // bool first = false;
            // int idx_miss = 0; 
            // while(!first){
            //     if(not_missing[idx_miss]){
            //         idx_miss++; 
            //     } else{
            //         first = true; 
            //         std::cout << "first 0 in not_missing: " << idx_miss << std::endl;
            //     }

            // }


            // BinaryVector<fdapde::Dynamic> pinball_mask = partition_mask.second & not_missing;   
             
            // // check size
            // std::cout << "pinball_mask size: " << pinball_mask.size() << "=" << model.n_spatial_locs()*model.n_temporal_locs() << std::endl;

            // // pinball evaluation
            // double pinball = 0.;

            // DVector<double> hat_y = model_global.Psi() * model.f();   // non-parametric field --> Psi of global model, otherswise it set zeros !! 
            // std::cout << "min coeff of model.f():" << model.f().minCoeff() << std::endl;
            // std::cout << "max coeff of model.f():" << model.f().maxCoeff() << std::endl;
            // std::cout << "max model.Psi():" << model.Psi().coeffs().maxCoeff() << std::endl;
            // std::cout << "hat_y size:" << hat_y.size() << std::endl;

            // // first unroll y so that we can access with i index 
            // DVector<double> y_vector = my_unroll(y);

            // if (model_type == "param") { hat_y += model_global.X() * model.beta(); }

            // for (std::size_t i = 0, sz = pinball_mask.size(); i < sz; ++i) {

            //     if(pinball_mask[i]){    // not a missing value
                    
            //         std::cout << "y_vector(i): " << y_vector(i) << std::endl;
            //         std::cout << "hat_y(i): " << hat_y(i) << std::endl;

            //         pinball += my_pinball_loss(y_vector(i) - hat_y(i), alpha);     // note: use y, not model.y() since model.y() is masked! 

            //     }
            // }
            // std::cout << "pinball: " << pinball << std::endl;
            // std::cout << "n_test: " << n_test << std::endl;

            // CV_Error(fold,0) = pinball / n_test; 

            // std::cout << "CV_Error(fold,0): " << CV_Error(fold,0) << std::endl;


        }

        // Save solution
        std::cout << "Save scores" << std::endl;

        const static Eigen::IOFormat CSVFormatscores(Eigen::FullPrecision, Eigen::DontAlignCols, ", ", "\n");
        std::ofstream filescores(solutions_path + "/alpha_" + alpha_string + "/eps_" + eps_string + "/CV" + "/Kfold_scores_pinball.csv");
        if(filescores.is_open()){
            filescores << scores_pinball.format(CSVFormatscores);
            filescores.close();
        }

        const static Eigen::IOFormat CSVFormatscores_rmse(Eigen::FullPrecision, Eigen::DontAlignCols, ", ", "\n");
        std::ofstream filescores_rmse(solutions_path + "/alpha_" + alpha_string + "/eps_" + eps_string + "/CV" + "/Kfold_scores_rmse.csv");
        if(filescores_rmse.is_open()){
            filescores_rmse << scores_rmse.format(CSVFormatscores_rmse);
            filescores_rmse.close();
        }

        const static Eigen::IOFormat CSVFormatscores_rrmse(Eigen::FullPrecision, Eigen::DontAlignCols, ", ", "\n");
        std::ofstream filescores_rrmse(solutions_path + "/alpha_" + alpha_string + "/eps_" + eps_string + "/CV" + "/Kfold_scores_rrmse.csv");
        if(filescores_rrmse.is_open()){
            filescores_rrmse << scores_rrmse.format(CSVFormatscores_rmse);
            filescores_rrmse.close();
        }

        idx++; 

    }        

}
