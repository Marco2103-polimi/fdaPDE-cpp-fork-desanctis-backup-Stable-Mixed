// This file is part of fdaPDE, a C++ library for physics-informed
// spatial and functional data analysis.

// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.

// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.

// You should have received a copy of the GNU General Public License
// along with this program.  If not, see <http://www.gnu.org/licenses/>.

#include <fdaPDE/core.h>
#include <gtest/gtest.h>   // testing framework

#include <cstddef>
using fdapde::core::advection;
using fdapde::core::diffusion;
using fdapde::core::fem_order;
using fdapde::core::FEM;
using fdapde::core::Grid;
using fdapde::core::laplacian;
using fdapde::core::PDE;
using fdapde::core::Triangulation;

#include "../../fdaPDE/models/regression/mqsrpde.h"
#include "../../fdaPDE/models/sampling_design.h"
using fdapde::models::SRPDE;
using fdapde::models::MQSRPDE;
using fdapde::models::SpaceOnly;

#include "../../fdaPDE/models/regression/gcv.h"
using fdapde::models::ExactEDF;
using fdapde::models::GCV;
using fdapde::models::StochasticEDF;
using fdapde::models::Sampling;

#include "../../fdaPDE/calibration/kfold_cv.h"
#include "../../fdaPDE/calibration/rmse.h"
using fdapde::calibration::KCV;
using fdapde::calibration::RMSE;

#include "utils/constants.h"
#include "utils/mesh_loader.h"
#include "utils/utils.h"
using fdapde::testing::almost_equal;
using fdapde::testing::MeshLoader;
using fdapde::testing::read_mtx;
using fdapde::testing::read_csv;

using namespace std::chrono;  // for time comparison 


// test 2
//    domain:       unit square
//    sampling:     locations != nodes  (+ minimum distance criterion)
//    penalization: constant PDE coefficients 
//    covariates:   yeas
//    BC:           no
//    order FE:     1
//    GCV optimization: grid exact
TEST(gcv_msqrpde_test1, trial3) {

    // path test  
    const std::string trial_number = "3"; 
    std::string R_path = "/mnt/c/Users/marco/OneDrive - Politecnico di Milano/Corsi/PhD/Codice/models/MQSRPDE/Tests/Test_1/trial_3";   

    const bool measure_time = true; 
    std::vector<unsigned int> sample_sizes; 
    if(measure_time){
        sample_sizes = {81, 169, 324, 676, 1369};
    } else{
        sample_sizes = {169};
    }

    const unsigned int n_sim = 50;

    const unsigned int sim_start = 1; 
    const std::string gcv_refinement = "fine";    // "lasco" "fine"
    double lambdas_step; 
    if(gcv_refinement == "lasco"){
        lambdas_step = 0.5;
    } 
    if(gcv_refinement == "fine"){
        lambdas_step = 0.1;    
    } 

    // define domain
    MeshLoader<Triangulation<2, 2>> domain("unit_square_25");  

    // rhs 
    DMatrix<double> u = DMatrix<double>::Zero(domain.mesh.n_cells() * 3, 1);

    // define regularizing PDE

    // lap 
    // if(pde_type != "_lap")
    //     std::cout << "ERROR: YOU WANT TO USE K = I BUT YOU ARE USING SOMETHING ELSE" << std::endl; 
    // auto L = -laplacian<FEM>();   
    // PDE<decltype(domain.mesh), decltype(L), DMatrix<double>, FEM, fem_order<1>> problem(domain.mesh, L, u);

    // // K = K_true
    // if(pde_type != "_Ktrue")
    //     std::cout << "ERROR: YOU WANT TO USE K = K_true BUT YOU ARE USING SOMETHING ELSE" << std::endl;
    // SMatrix<2> K = read_csv<double>(R_path + "/data/true/K_true.csv"); 
    // auto L = -diffusion<FEM>(K);  
    // PDE<decltype(domain.mesh), decltype(L), DMatrix<double>, FEM, fem_order<1>> problem(domain.mesh, L, u);

    // define statistical model
    std::vector<double> alphas = {0.01, 0.02, 0.03, 0.05, 
                                  0.10, 0.25, 
                                  0.50, 
                                  0.75, 0.90, 
                                  0.91, 0.92, 0.93, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99};  

    // define grid of lambda values
    std::vector<std::string> lambda_selection_types = {"eps1e-1"};    // ATT: vedi se giù esiste 
    std::vector<double> lambdas_1; std::vector<double> lambdas_2; std::vector<double> lambdas_3; std::vector<double> lambdas_5;
    std::vector<double> lambdas_10; std::vector<double> lambdas_25; 
    std::vector<double> lambdas_50;
    std::vector<double> lambdas_75; std::vector<double> lambdas_90; 
    std::vector<double> lambdas_91; std::vector<double> lambdas_92; std::vector<double> lambdas_93;  std::vector<double> lambdas_94; std::vector<double> lambdas_95; std::vector<double> lambdas_96;  std::vector<double> lambdas_97; std::vector<double> lambdas_98; std::vector<double> lambdas_99; 
    

    // // lasco
    // for(double x = -7.0; x <= -1.0; x += lambdas_step) lambdas_1.push_back(std::pow(10, x));
    // for(double x = -7.0; x <= -1.0; x += lambdas_step) lambdas_2.push_back(std::pow(10, x));
    // for(double x = -7.0; x <= -1.0; x += lambdas_step) lambdas_3.push_back(std::pow(10, x));
    // for(double x = -7.0; x <= -1.0; x += lambdas_step) lambdas_5.push_back(std::pow(10, x)); 

    // for(double x = -7.0; x <= -1.0; x += lambdas_step) lambdas_10.push_back(std::pow(10, x)); 
    // for(double x = -7.0; x <= -1.0; x += lambdas_step) lambdas_25.push_back(std::pow(10, x));

    // for(double x = -7.0; x <= -1.0; x += lambdas_step) lambdas_50.push_back(std::pow(10, x)); 

    // for(double x = -7.0; x <= -1.0; x += lambdas_step) lambdas_75.push_back(std::pow(10, x)); 
    // for(double x = -7.0; x <= -1.0; x += lambdas_step) lambdas_90.push_back(std::pow(10, x));

    // for(double x = -7.0; x <= -1.0; x += lambdas_step) lambdas_91.push_back(std::pow(10, x));
    // for(double x = -7.0; x <= -1.0; x += lambdas_step) lambdas_92.push_back(std::pow(10, x));
    // for(double x = -7.0; x <= -1.0; x += lambdas_step) lambdas_93.push_back(std::pow(10, x));
    // for(double x = -7.0; x <= -1.0; x += lambdas_step) lambdas_94.push_back(std::pow(10, x));
    // for(double x = -7.0; x <= -1.0; x += lambdas_step) lambdas_95.push_back(std::pow(10, x));
    // for(double x = -7.0; x <= -1.0; x += lambdas_step) lambdas_96.push_back(std::pow(10, x));
    // for(double x = -7.0; x <= -1.0; x += lambdas_step) lambdas_97.push_back(std::pow(10, x));
    // for(double x = -7.0; x <= -1.0; x += lambdas_step) lambdas_98.push_back(std::pow(10, x)); 
    // for(double x = -7.0; x <= -1.0; x += lambdas_step) lambdas_99.push_back(std::pow(10, x));

    // fine
    for(double x = -6.5; x <= -3.5; x += lambdas_step) lambdas_1.push_back(std::pow(10, x));
    for(double x = -6.5; x <= -3.5; x += lambdas_step) lambdas_2.push_back(std::pow(10, x));
    for(double x = -6.5; x <= -3.5; x += lambdas_step) lambdas_3.push_back(std::pow(10, x));
    for(double x = -6.5; x <= -3.5; x += lambdas_step) lambdas_5.push_back(std::pow(10, x)); 

    for(double x = -6.5; x <= -3.5; x += lambdas_step) lambdas_10.push_back(std::pow(10, x)); 
    for(double x = -6.0; x <= -3.0; x += lambdas_step) lambdas_25.push_back(std::pow(10, x));

    for(double x = -5.5; x <= -3.0; x += lambdas_step) lambdas_50.push_back(std::pow(10, x)); 

    for(double x = -6.0; x <= -3.0; x += lambdas_step) lambdas_75.push_back(std::pow(10, x)); 
    for(double x = -6.5; x <= -3.5; x += lambdas_step) lambdas_90.push_back(std::pow(10, x));

    for(double x = -6.8; x <= -3.5; x += lambdas_step) lambdas_91.push_back(std::pow(10, x));
    for(double x = -6.8; x <= -3.5; x += lambdas_step) lambdas_92.push_back(std::pow(10, x));
    for(double x = -6.8; x <= -3.5; x += lambdas_step) lambdas_93.push_back(std::pow(10, x));
    for(double x = -6.8; x <= -3.5; x += lambdas_step) lambdas_94.push_back(std::pow(10, x));
    for(double x = -6.8; x <= -3.5; x += lambdas_step) lambdas_95.push_back(std::pow(10, x));
    for(double x = -6.8; x <= -3.5; x += lambdas_step) lambdas_96.push_back(std::pow(10, x));
    for(double x = -6.8; x <= -3.5; x += lambdas_step) lambdas_97.push_back(std::pow(10, x));
    for(double x = -6.8; x <= -3.5; x += lambdas_step) lambdas_98.push_back(std::pow(10, x)); 
    for(double x = -6.8; x <= -3.5; x += lambdas_step) lambdas_99.push_back(std::pow(10, x));

    double best_lambda; 

    // Simulations  // auto sim : sims
    for(sample_size : sample_sizes){

        // Read covariates and locations
        DMatrix<double> loc; 
        if(measure_time){
            loc = read_csv<double>(R_path + "/sample_sizes/n_" + std::to_string(sample_size) "/locs.csv");
        } else{
            loc = read_csv<double>(R_path + "/locs.csv");
        }

        DMatrix<double> loc = read_csv<double>(R_path + "/locs.csv");
        std::cout << "dim locs " << loc.rows() << ";" << loc.cols() << std::endl; 

        for(auto sim = 1; sim <= n_sim; ++sim){
            std::cout << "--------------------Simulation #" << std::to_string(sim) << "-------------" << std::endl; 
    
            // K = K_est
            // if(pde_type != "_casc")
            //     std::cout << "ERROR: YOU WANT TO USE K = K_est BUT YOU ARE USING SOMETHING ELSE" << std::endl; 
            
            SMatrix<2> K; 
            if(measure_time){
                K = read_csv<double>(R_path + "/sample_sizes/n_" + std::to_string(sample_size) "/sim_" + std::to_string(sim) + "/K.csv"); 
            } else{
                K = read_csv<double>(R_path + "/simulations/sim_" + std::to_string(sim) + "/K.csv"); 
            }
    
            auto L = -diffusion<FEM>(K);   // anisotropic diffusion  
            PDE<decltype(domain.mesh), decltype(L), DMatrix<double>, FEM, fem_order<1>> problem(domain.mesh, L, u);
    
            for(auto alpha : alphas){
    
                unsigned int alpha_int = alpha*100; 
                std::string alpha_string = std::to_string(alpha_int); 
    
                std::cout << "------------------alpha=" << alpha_string << "-----------------" << std::endl; 
    
                // load data from .csv files
                DMatrix<double> y; 
                if(measure_time){
                    y = read_csv<double>(R_path + "/sample_sizes/n_" + std::to_string(sample_size) + "/sim_" + std::to_string(sim) + "/y.csv"); 
                } else{
                    y = read_csv<double>(R_path + "/simulations/sim_" + std::to_string(sim) + "/y.csv");
                }              
                std::cout << "dim y " << y.size() << std::endl; 
                
                BlockFrame<double, int> df;
                df.insert(OBSERVATIONS_BLK, y);
                // df.insert(DESIGN_MATRIX_BLK, X);
    
                // GCV:
                for(auto lambda_selection_type : lambda_selection_types){
                    
                    // caso nonparam con K=I
                    std::string solutions_path_gcv; 
                    if(measure_time){
                        solutions_path_gcv = R_path + "/sample_sizes/n_" + std::to_string(sample_size) + "/sim_" + std::to_string(sim) + "/single/gcv_smooth_" + lambda_selection_type + "/" + gcv_refinement; 
                    } else{
                        solutions_path_gcv = R_path + "/simulations/sim_" + std::to_string(sim) + "/single/gcv_smooth_" + lambda_selection_type + "/" + gcv_refinement; 
                    }
                    
                    std::cout << solutions_path_gcv << std::endl; 
    
                    std::vector<double> lambdas;
                    if(almost_equal(alpha, 0.01)){
                        lambdas = lambdas_1; 
                    }  
                    if(almost_equal(alpha, 0.02)){
                        lambdas = lambdas_2; 
                    }
                    if(almost_equal(alpha, 0.03)){
                        lambdas = lambdas_3; 
                    }  
                    if(almost_equal(alpha, 0.05)){
                        lambdas = lambdas_5; 
                    }  
                    if(almost_equal(alpha, 0.10)){
                        lambdas = lambdas_10; 
                    }  
                    if(almost_equal(alpha, 0.25)){
                        lambdas = lambdas_25; 
                    }  
                    if(almost_equal(alpha, 0.50)){
                        lambdas = lambdas_50; 
                    }  
                    if(almost_equal(alpha, 0.75)){
                        lambdas = lambdas_75; 
                    }  
                    if(almost_equal(alpha, 0.90)){
                        lambdas = lambdas_90; 
                    } 
                    if(almost_equal(alpha, 0.91)){
                        lambdas = lambdas_91; 
                    }   
                    if(almost_equal(alpha, 0.92)){
                        lambdas = lambdas_92; 
                    }  
                    if(almost_equal(alpha, 0.93)){
                        lambdas = lambdas_93; 
                    } 
                    if(almost_equal(alpha, 0.94)){
                        lambdas = lambdas_94; 
                    }   
                    if(almost_equal(alpha, 0.95)){
                        lambdas = lambdas_95; 
                    } 
                    if(almost_equal(alpha, 0.96)){
                        lambdas = lambdas_96; 
                    }    
                    if(almost_equal(alpha, 0.97)){
                        lambdas = lambdas_97; 
                    }    
                    if(almost_equal(alpha, 0.98)){
                        lambdas = lambdas_98; 
                    }  
                    if(almost_equal(alpha, 0.99)){
                        lambdas = lambdas_99; 
                    }  
    
                    // define lambda sequence as matrix 
                    DMatrix<double> lambdas_mat;
                    lambdas_mat.resize(lambdas.size(), 1); 
                    for(auto i = 0; i < lambdas_mat.rows(); ++i){
                        lambdas_mat(i,0) = lambdas[i]; 
                    }                
    
                    // Start measuring time
                    auto start_time_gcv = high_resolution_clock::now();
    
                    QSRPDE<SpaceOnly> model_gcv(problem, Sampling::pointwise, alpha);
                    model_gcv.set_spatial_locations(loc);
    
                    if(lambda_selection_type == "eps1e-3"){
                        model_gcv.set_eps_power(-3.0); 
                    }
                    if(lambda_selection_type == "eps1e-2"){
                        model_gcv.set_eps_power(-2.0); 
                    }
                    if(lambda_selection_type == "eps1e-1.5"){
                        model_gcv.set_eps_power(-1.5); 
                    }
                    if(lambda_selection_type == "eps1e-1"){
                        model_gcv.set_eps_power(-1.0); 
                    }
                    
                    model_gcv.set_data(df);
                    model_gcv.init();
    
                    // define GCV function and grid of \lambda_D values
                    auto GCV = model_gcv.gcv<ExactEDF>();
                    // optimize GCV
                    Grid<fdapde::Dynamic> opt;
                    opt.optimize(GCV, lambdas_mat);
    
                    // Stop measuring time
                    auto stop_time_gcv = high_resolution_clock::now();
                    auto duration_gcv = duration_cast<milliseconds>(stop_time_gcv - start_time_gcv).count();
                    std::cout << "Execution time GCV: " << duration_gcv << " ms" << std::endl;
    
                    
                    best_lambda = opt.optimum()(0,0);
            
                    std::cout << "Best lambda is: " << std::setprecision(16) << best_lambda << std::endl; 
    
                    // // Save lambda sequence 
                    // std::ofstream fileLambdaS(solutions_path_gcv + "/lambdas_seq_alpha_" + alpha_string + ".csv");
                    // for(std::size_t i = 0; i < lambdas.size(); ++i) 
                    //     fileLambdaS << std::setprecision(16) << lambdas[i] << "\n"; 
                    // fileLambdaS.close();
    
                    // Save lambda GCVopt for all alphas
                    std::ofstream fileLambdaoptS(solutions_path_gcv + "/lambdas_opt_alpha_" + alpha_string + ".csv");
                    if(fileLambdaoptS.is_open()){
                        fileLambdaoptS << std::setprecision(16) << best_lambda;
                        fileLambdaoptS.close();
                    }
    
                    // // Save GCV 
                    // std::ofstream fileGCV_scores(solutions_path_gcv + "/score_alpha_" + alpha_string + ".csv");
                    // for(std::size_t i = 0; i < GCV.gcvs().size(); ++i) 
                    //     fileGCV_scores << std::setprecision(16) << std::sqrt(GCV.gcvs()[i]) << "\n"; 
                    // fileGCV_scores.close();
    
    
                    std::ofstream file_time_gcv(solutions_path_gcv + "/time_gcv_" + std::to_string(alpha_int) + ".csv"); 
                    if(file_time_gcv.is_open()) {
                        file_time_gcv << duration_gcv << "\n"; // Write execution time
                        file_time_gcv.close();
                    }
    
    
                }
    
            }
    
    
        }
    

    }


}




// Run 
// test 2 
//    domain:       unit square
//    sampling:     locations != nodes
//    penalization: constant coefficients PDE
//    covariates:   yes
//    BC:           no
//    order FE:     1
TEST(mqsrpde_test1, trial3_run) {
    
    // path test  
    const std::string trial_number = "3"; 
    std::string R_path = "/mnt/c/Users/marco/OneDrive - Politecnico di Milano/Corsi/PhD/Codice/models/MQSRPDE/Tests/Test_1/trial_3";   

    const bool measure_time = true; 
    std::vector<unsigned int> sample_sizes; 
    if(measure_time){
        sample_sizes = {81, 169, 324, 676, 1369};
    } else{
        sample_sizes = {169};
    }

    const unsigned int n_sim = 50;       
    // std::vector<unsigned int> sims = {7, 15, 16};
    const unsigned int sim_start = 1; 
    const std::string gcv_refinement = "fine"; 

    const std::string gamma_str = "1";
    const double gamma_value = 1.;  
    const unsigned int max_it_convergence_loop = 20; 

    // define domain
    MeshLoader<Triangulation<2, 2>> domain("unit_square_25");  
    const std::string lambda_selection = "eps1e-1"; 
    //const std::string pde_type = "_lap";    // "_Ktrue" "_lap" "_casc"
    const bool single_est = true;
    const bool mult_est = true; 

    // rhs 
    DMatrix<double> u = DMatrix<double>::Zero(domain.mesh.n_cells() * 3, 1);

    // // lap 
    // if(pde_type != "_lap")
    //     std::cout << "ERROR: YOU WANT TO USE K = I BUT YOU ARE USING SOMETHING ELSE" << std::endl; 
    // auto L = -laplacian<FEM>(); 
    // PDE<decltype(domain.mesh), decltype(L), DMatrix<double>, FEM, fem_order<1>> problem(domain.mesh, L, u);  


    // define statistical model
    std::vector<double> alphas = {0.01, 0.02, 0.03, 0.05, 
                                  0.10, 0.25, 
                                  0.50, 
                                  0.75, 0.90, 
                                  0.91, 0.92, 0.93, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99};  


   
    // Single estimations
    if(single_est){

        std::cout << "-----------------------SINGLE running---------------" << std::endl;

        for(sample_size : sample_sizes){

            // Read locs
            DMatrix<double> loc; 
            if(measure_time){
                loc = read_csv<double>(R_path + "/sample_sizes/n_" + std::to_string(sample_size) + "/locs.csv"); 
            } else{
                loc = read_csv<double>(R_path + "/locs.csv"); 
            }
            
            for(auto sim = sim_start; sim <= n_sim; ++sim){

                std::cout << "--------------------Simulation #" << std::to_string(sim) << "-------------" << std::endl; 

                // K = K_est
                // if(pde_type != "_casc")
                //     std::cout << "ERROR: YOU WANT TO USE K = K_est BUT YOU ARE USING SOMETHING ELSE" << std::endl; 
                
                SMatrix<2> K; 
                if(measure_time){
                    K = read_csv<double>(R_path + "/sample_sizes/n_" + std::to_string(sample_size) + "/sim_" + std::to_string(sim) + "/K.csv"); 
                } else{
                    K = read_csv<double>(R_path + "/simulations/sim_" + std::to_string(sim) + "/K.csv"); 
                }
     
                
                auto L = -diffusion<FEM>(K);   // anisotropic diffusion  
                PDE<decltype(domain.mesh), decltype(L), DMatrix<double>, FEM, fem_order<1>> problem(domain.mesh, L, u);

                // load data from .csv files
                DMatrix<double> y; 
                if(measure_time){
                    y = read_csv<double>(R_path + "/sample_sizes/n_" + std::to_string(sample_size) + "/sim_" + std::to_string(sim) + "/y.csv"); 
                } else{
                    y = read_csv<double>(R_path + "/simulations/sim_" + std::to_string(sim) + "/y.csv");
                }
                unsigned int idx = 0; 

                // nonparam
                std::string solution_path; 
                if(measure_time){
                    solution_path = R_path + "/sample_sizes/n_" + std::to_string(sample_size) + "/sim_" + std::to_string(sim) + "/single/gcv_smooth_" + lambda_selection + "/" + gcv_refinement; 
                } else{
                    solution_path = R_path + "/simulations/sim_" + std::to_string(sim) + "/single/gcv_smooth_" + lambda_selection + "/" + gcv_refinement; 
                }

                for(double alpha : alphas){

                    // set model data
                    BlockFrame<double, int> df;
                    df.insert(OBSERVATIONS_BLK, y);
                  
                    unsigned int alpha_int = alphas[idx]*100;  
                    double lambda; 
                    std::ifstream fileLambda(solution_path + "/lambdas_opt_alpha_" + std::to_string(alpha_int) + ".csv");
                    if(fileLambda.is_open()){
                        fileLambda >> lambda; 
                        std::cout << "lambda=" << lambda << std::endl; 
                        fileLambda.close();
                    }

                    // Start measuring time
                    auto start_time_single = high_resolution_clock::now();

                    QSRPDE<SpaceOnly> model(problem, Sampling::pointwise, alpha);
                    model.set_spatial_locations(loc);
                    model.set_lambda_D(lambda);

                    // df.insert(DESIGN_MATRIX_BLK, X);
                    model.set_data(df);

                    // solve smoothing problem
                    model.init();
                    model.solve();

                    // Stop measuring time
                    auto stop_time_single = high_resolution_clock::now();
                    auto duration_single = duration_cast<milliseconds>(stop_time_single - start_time_single).count();
                    std::cout << "Execution time Single: " << duration_single << " ms" << std::endl;


                    // Save solution
                    DMatrix<double> computedF = model.f();
                    const static Eigen::IOFormat CSVFormatf(Eigen::FullPrecision, Eigen::DontAlignCols, ", ", "\n");
                    std::ofstream filef(solution_path + "/f_" + std::to_string(alpha_int) + ".csv");
                    if(filef.is_open()){
                        filef << computedF.format(CSVFormatf);
                        filef.close();
                    }

                    // DMatrix<double> computedFn = model.Psi()*model.f();
                    // const static Eigen::IOFormat CSVFormatfn(Eigen::FullPrecision, Eigen::DontAlignCols, ", ", "\n");
                    // std::ofstream filefn(solution_path + "/fn_" + std::to_string(alpha_int) + ".csv");
                    // if(filefn.is_open()){
                    //     filefn << computedFn.format(CSVFormatfn);
                    //     filefn.close();
                    // }

                    std::ofstream file_time_single(solution_path + "/time_" + std::to_string(alpha_int) + ".csv"); 
                    if(file_time_single.is_open()) {
                        file_time_single << duration_single << "\n"; // Write execution time
                        file_time_single.close();
                    }


                    idx++;
                }

            }

        }

    }


    // Simultaneous estimations
    if(mult_est){


        for(sample_size : sample_sizes){

            // Read locs
            DMatrix<double> loc; 
            if(measure_time){
                loc = read_csv<double>(R_path + "/sample_sizes/n_" + std::to_string(sample_size) + "/locs.csv"); 
            } else{
                loc = read_csv<double>(R_path + "/locs.csv"); 
            }

            for(auto sim = sim_start; sim <= n_sim; ++sim){

                std::cout << "--------------------Simulation #" << std::to_string(sim) << "-------------" << std::endl; 

                // K = K_est
                // if(pde_type != "_casc")
                //     std::cout << "ERROR: YOU WANT TO USE K = K_est BUT YOU ARE USING SOMETHING ELSE" << std::endl; 
                SMatrix<2> K; 
                if(measure_time){
                    K = read_csv<double>(R_path + "/sample_sizes/n_" + std::to_string(sample_size) + "/sim_" + std::to_string(sim) + "/K.csv"); 
                } else{
                    K = read_csv<double>(R_path + "/simulations/sim_" + std::to_string(sim) + "/K.csv"); 
                }
                
                auto L = -diffusion<FEM>(K);   // anisotropic diffusion  
                PDE<decltype(domain.mesh), decltype(L), DMatrix<double>, FEM, fem_order<1>> problem(domain.mesh, L, u);


                DMatrix<double> y; 
                if(measure_time){
                    y = read_csv<double>(R_path + "/sample_sizes/n_" + std::to_string(sample_size) + "/sim_" + std::to_string(sim) + "/y.csv"); 
                } else{
                    y = read_csv<double>(R_path + "/simulations/sim_" + std::to_string(sim) + "/y.csv");
                }

                // set model data
                BlockFrame<double, int> df;
                df.insert(OBSERVATIONS_BLK, y);

                // path
                std::string solution_path;
                std::string lambda_path;  
                if(measure_time){
                    solution_path = R_path + "/sample_sizes/n_" + std::to_string(sample_size) + "/multiple/gcv_smooth_" + lambda_selection + "/" + gcv_refinement;
                    lambda_path = R_path + "/sample_sizes/n_" + std::to_string(sample_size) + "/single/gcv_smooth_" + lambda_selection + "/" + gcv_refinement;
                } else{
                    solution_path = R_path + "/simulations/sim_" + std::to_string(sim) + "/multiple/gcv_smooth_" + lambda_selection + "/" + gcv_refinement;
                    lambda_path = R_path + "/simulations/sim_" + std::to_string(sim) + "/single/gcv_smooth_" + lambda_selection + "/" + gcv_refinement;
                }

                // use optimal lambda to avoid possible numerical issues
                DMatrix<double> lambdas;
                DVector<double> lambdas_temp; 
                lambdas_temp.resize(alphas.size());
                for(std::size_t idx = 0; idx < alphas.size(); ++idx){
                    unsigned int alpha_int = alphas[idx]*100;  
                    std::ifstream fileLambdas(lambda_path + "/lambdas_opt_alpha_" + std::to_string(alpha_int) + ".csv");
                    if(fileLambdas.is_open()){
                        fileLambdas >> lambdas_temp(idx); 
                        std::cout << "lambdas_temp(idx)=" << lambdas_temp(idx) << std::endl; 
                        fileLambdas.close();
                    }
                }
                lambdas = lambdas_temp;  

                // Start measuring time
                auto start_time_mult = high_resolution_clock::now();

                MQSRPDE<SpaceOnly> model(problem, Sampling::pointwise, alphas);
                model.set_spatial_locations(loc);
                model.set_preprocess_option(false); 
                model.set_forcing_option(false);
                model.set_max_iter(max_it_convergence_loop); 
                model.set_gamma_init(gamma_value); 
                
                model.setLambdas_D(lambdas);

                // df.insert(DESIGN_MATRIX_BLK, X);
                model.set_data(df);

                // solve smoothing problem
                model.init();
                model.solve();

                // Stop measuring time
                auto stop_time_mult = high_resolution_clock::now();
                auto duration_mult = duration_cast<milliseconds>(stop_time_mult - start_time_mult).count();
                std::cout << "Execution time Multiple: " << duration_mult << " ms" << std::endl;

                // // Save solution
                // DMatrix<double> computedF = model.f();
                // const static Eigen::IOFormat CSVFormatf(Eigen::FullPrecision, Eigen::DontAlignCols, ", ", "\n");
                // std::ofstream filef(solution_path + "/f_all.csv");
                // if(filef.is_open()){
                //     filef << computedF.format(CSVFormatf);
                //     filef.close();
                // }

                // DMatrix<double> computedFn = model.Psi_mult()*model.f();
                // const static Eigen::IOFormat CSVFormatfn(Eigen::FullPrecision, Eigen::DontAlignCols, ", ", "\n");
                // std::ofstream filefn(solution_path + "/fn_all.csv");
                // if(filefn.is_open()){
                //     filefn << computedFn.format(CSVFormatfn);
                //     filefn.close();
                // }

                std::ofstream file_time_mult(solution_path + "/time_all.csv"); 
                if(file_time_mult.is_open()) {
                    file_time_mult << duration_mult << "\n"; // Write execution time
                    file_time_mult.close();
                }                
            

            }
        

        }

  
    
    }


}
