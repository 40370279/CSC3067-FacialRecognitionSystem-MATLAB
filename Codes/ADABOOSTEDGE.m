clear; clc;

addpath('/Users/lewismcgrogan/Documents/MATLAB/CSC3067_Group_Project/CSC3067 Group Project/Codes/functions');
addpath('/Users/lewismcgrogan/Documents/MATLAB/CSC3067_Group_Project/CSC3067 Group Project/SVM-KM');

train_folder = '/Users/lewismcgrogan/Documents/MATLAB/CSC3067_Group_Project/CSC3067 Group Project/Data/images/train';
[train_images, train_labels] = loadFaceImagesFromFolder(train_folder, 0);

train_labels(train_labels == 0) = -1;

% augmented
disp('left right inverse augmented ');
augmented_images = [train_images; fliplr(train_images)];
augmented_labels = [train_labels; train_labels];

% Edge Feature
height = 27; width = 18;
num_train = size(augmented_images, 1);
edge_feature_size = height * width;
train_features = zeros(num_train, edge_feature_size);

for i = 1:num_train
    current_image = reshape(augmented_images(i, :), [height, width]);
    current_edges = edge(current_image, 'Canny'); % Using Canny edge detection
    train_features(i, :) = current_edges(:)'; % Flatten the edge map
end

save('edge_feature_size.mat', 'edge_feature_size');

num_iterations = 10; % times of weak classifier
weights = ones(num_train, 1) / num_train; 
boosting_models = cell(num_iterations, 1); 
alpha_values = zeros(num_iterations, 1); 

% estimateKernelScale
disp('estimate KernelScale...');
kernelScale = estimateKernelScale(train_features);

% ADABOOST training start
for t = 1:num_iterations
    sampling_weights = weights / sum(weights);
    sampled_indices = randsample(1:num_train, num_train, true, sampling_weights);
    sampled_features = train_features(sampled_indices, :);
    sampled_labels = augmented_labels(sampled_indices);

    % train SVM
    disp(['training ', num2str(t), 'classifier']);
    c = 10; 
    lambda = 1e-5; 
    kernel = 'gaussian';
    kerneloption = kernelScale;

    [xsup, w, w0] = svmclassL2(sampled_features, sampled_labels, c, lambda, kernel, kerneloption);
    
    % SVM
    svm_features = train_features * xsup';

    % KNN(K=1 so just NN 😊)
    k = 1; 
    knn_model.features = svm_features;
    knn_model.labels = augmented_labels;
    knn_model.k = k;

    % weak classifier saving
    boosting_models{t}.svm.xsup = xsup;
    boosting_models{t}.svm.w = w;
    boosting_models{t}.svm.w0 = w0;
    boosting_models{t}.svm.kernel = kernel;
    boosting_models{t}.svm.kerneloption = kerneloption;
    boosting_models{t}.knn = knn_model;

    % weak classifier error
    knn_predicted_labels = zeros(num_train, 1);
    for i = 1:num_train
        distances = sum((knn_model.features - svm_features(i, :)).^2, 2);
        [~, nearest_index] = min(distances);
        knn_predicted_labels(i) = knn_model.labels(nearest_index); 
    end

    misclassified = (knn_predicted_labels ~= augmented_labels);
    error_rate = sum(weights .* misclassified) / sum(weights);
    
    alpha_values(t) = 0.5 * log((1 - error_rate) / max(error_rate, eps));
    
    weights = weights .* exp(-alpha_values(t) * augmented_labels .* knn_predicted_labels);
    
    fprintf(' weak classifier %d completed, error rate: %.4f\n ', t, error_rate);
end

% saving
boosting_model.boosting_models = boosting_models;
boosting_model.alpha_values = alpha_values;
save('AdaBoost_SVM_K1_KNN_Model.mat', 'boosting_model');
disp('adaboost trained and saved');

% ///////testing part ///////
[test_images, test_labels] = loadFaceImagesFromFolder('/Users/lewismcgrogan/Documents/MATLAB/CSC3067_Group_Project/CSC3067 Group Project/Data/images/test', 0);
test_labels(test_labels == 0) = -1;

% Edge Feature Extraction (Testing Set)
disp('extract Edge Features (Test Set)');
height = 27; width = 18;
num_test = size(test_images, 1);
test_features = zeros(num_test, edge_feature_size);

for i = 1:num_test
    current_image = reshape(test_images(i, :), [height, width]);
    current_edges = edge(current_image, 'Canny');
    test_features(i, :) = current_edges(:)'; % Flatten the edge map
end

% Adaboost
load('AdaBoost_SVM_K1_KNN_Model.mat', 'boosting_model');
boosting_models = boosting_model.boosting_models;
alpha_values = boosting_model.alpha_values;

final_decision_values = zeros(num_test, 1);
for t = 1:length(boosting_models)
    % SVM part
    xsup = boosting_models{t}.svm.xsup;
    w = boosting_models{t}.svm.w;
    w0 = boosting_models{t}.svm.w0;
    kernel = boosting_models{t}.svm.kernel;
    kerneloption = boosting_models{t}.svm.kerneloption;
    svm_test_features = test_features * xsup';
    
    % KNN part
    knn_model = boosting_models{t}.knn;
    knn_predicted_labels = zeros(num_test, 1);
    for j = 1:num_test
        distances = sum((knn_model.features - svm_test_features(j, :)).^2, 2);
        [~, nearest_index] = min(distances);
        knn_predicted_labels(j) = knn_model.labels(nearest_index);
    end
    final_decision_values = final_decision_values + alpha_values(t) * knn_predicted_labels;
end

% calculate performance
predicted_labels = sign(final_decision_values);
TP = sum((predicted_labels == 1) & (test_labels == 1));
FP = sum((predicted_labels == 1) & (test_labels == -1));
TN = sum((predicted_labels == -1) & (test_labels == -1));
FN = sum((predicted_labels == -1) & (test_labels == 1));
accuracy = (TP + TN) / (TP + FP + TN + FN) * 100;

disp(['TP (True Positive): ', num2str(TP)]);
disp(['FP (False Positive): ', num2str(FP)]);
disp(['TN (True Negative): ', num2str(TN)]);
disp(['FN (False Negative): ', num2str(FN)]);
disp(['Accuracy: ', num2str(accuracy), '%']);

% draw curve
[rocX, rocY, ~, AUC] = perfcurve(test_labels, final_decision_values, 1);
figure;
plot(rocX, rocY, 'b-', 'LineWidth', 2);
xlabel('False Positive Rate');
ylabel('True Positive Rate');
title(['ROC Curve (AUC = ', num2str(AUC), ')']);
grid on;
