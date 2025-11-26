clear; clc;

addpath('/Users/lewismcgrogan/Documents/MATLAB/CSC3067_Group_Project/CSC3067 Group Project/Codes/functions');
addpath('/Users/lewismcgrogan/Documents/MATLAB/CSC3067_Group_Project/CSC3067 Group Project/SVM-KM');

train_folder = '/Users/lewismcgrogan/Documents/MATLAB/CSC3067_Group_Project/CSC3067 Group Project/Data/images/train';
[train_images, train_labels] = loadFaceImagesFromFolder(train_folder, 0);

train_labels(train_labels == 0) = -1;

% Horizontal Flip
disp('Augmenting data with horizontal flip...');
augmented_images = [train_images; fliplr(train_images)];
augmented_labels = [train_labels; train_labels];

% LBP
height = 27; width = 18;
num_train = size(augmented_images, 1);
lbp_feature_size = 256; 

train_features = zeros(num_train, lbp_feature_size);

for i = 1:num_train
    current_image = reshape(augmented_images(i, :), [height, width]);
    
    % Compute LBP Features
    [rows, cols] = size(current_image);
    lbp = zeros(rows - 2, cols - 2, 'uint8');
    
    for r = 2:rows-1
        for c = 2:cols-1
            neighborhood = current_image(r-1:r+1, c-1:c+1);
            center = neighborhood(2, 2);
            binary_pattern = uint8(neighborhood >= center);
            binary_pattern(2, 2) = 0;
            weights = uint8([128, 64, 32; 1, 0, 16; 2, 4, 8]);
            lbp(r-1, c-1) = sum(binary_pattern .* weights, 'all');
        end
    end
    
    % Compute normalized histogram of LBP values
    train_features(i, :) = histcounts(lbp(:), 0:256, 'Normalization', 'probability');
    
    if mod(i, 10) == 0
        fprintf('Processed %d/%d training images...\n', i, num_train);
    end
end

num_iterations = 10; 
weights = ones(num_train, 1) / num_train;
boosting_models = cell(num_iterations, 1);
alpha_values = zeros(num_iterations, 1);

% Estimate Kernel Scale
disp('Estimating Kernel Scale...');
kernelScale = estimateKernelScale(train_features);

% AdaBoost Training
for t = 1:num_iterations
    sampling_weights = weights / sum(weights);
    sampled_indices = randsample(1:num_train, num_train, true, sampling_weights);
    sampled_features = train_features(sampled_indices, :);
    sampled_labels = augmented_labels(sampled_indices);

    % Train SVM
    disp(['Training weak classifier ', num2str(t), '...']);
    c = 10;
    lambda = 1e-5;
    kernel = 'gaussian';
    kerneloption = kernelScale;

    [xsup, w, w0] = svmclassL2(sampled_features, sampled_labels, c, lambda, kernel, kerneloption);

    % SVM Features
    svm_features = train_features * xsup';

    % KNN (K=1, so effectively NN)
    k = 1;
    knn_model.features = svm_features;
    knn_model.labels = augmented_labels;
    knn_model.k = k;

    % Save Weak Classifier
    boosting_models{t}.svm.xsup = xsup;
    boosting_models{t}.svm.w = w;
    boosting_models{t}.svm.w0 = w0;
    boosting_models{t}.svm.kernel = kernel;
    boosting_models{t}.svm.kerneloption = kerneloption;
    boosting_models{t}.knn = knn_model;

    % Weak Classifier Error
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

    fprintf('Weak classifier %d completed, error rate: %.4f\n', t, error_rate);
end

% Save Model
boosting_model.boosting_models = boosting_models;
boosting_model.alpha_values = alpha_values;
save('AdaBoost_SVM_K1_KNN_Model_LBP.mat', 'boosting_model');
disp('AdaBoost training completed and model saved.');

clear; clc;

addpath('/Users/lewismcgrogan/Documents/MATLAB/CSC3067_Group_Project/CSC3067 Group Project/Codes/functions');
addpath('/Users/lewismcgrogan/Documents/MATLAB/CSC3067_Group_Project/CSC3067 Group Project/SVM-KM');

test_folder = '/Users/lewismcgrogan/Documents/MATLAB/CSC3067_Group_Project/CSC3067 Group Project/Data/images/test';
disp('Loading test data...');
[test_images, test_labels] = loadFaceImagesFromFolder(test_folder, 0);

test_labels(test_labels == 0) = -1;

% LBP
height = 27; width = 18;
num_test = size(test_images, 1);
lbp_feature_size = 256;

test_features = zeros(num_test, lbp_feature_size);

disp('Extracting manual LBP features for test data...');
for i = 1:num_test
    current_image = reshape(test_images(i, :), [height, width]);
    
    % Compute LBP Features
    [rows, cols] = size(current_image);
    lbp = zeros(rows - 2, cols - 2, 'uint8');
    
    for r = 2:rows-1
        for c = 2:cols-1
            neighborhood = current_image(r-1:r+1, c-1:c+1);
            center = neighborhood(2, 2);
            binary_pattern = uint8(neighborhood >= center);
            binary_pattern(2, 2) = 0;
            weights = uint8([128, 64, 32; 1, 0, 16; 2, 4, 8]);
            lbp(r-1, c-1) = sum(binary_pattern .* weights, 'all');
        end
    end
    
    % Compute normalized histogram of LBP values
    test_features(i, :) = histcounts(lbp(:), 0:256, 'Normalization', 'probability');
    
    if mod(i, 10) == 0
        fprintf('Processed %d/%d test images...\n', i, num_test);
    end
end

% Load AdaBoost Model
model_path = 'AdaBoost_SVM_K1_KNN_Model_LBP.mat';
if ~isfile(model_path)
    error('AdaBoost model not found. Please ensure the model is trained and saved: %s', model_path);
end
disp('Loading AdaBoost model...');
load(model_path, 'boosting_model');

boosting_models = boosting_model.boosting_models;
alpha_values = boosting_model.alpha_values;

% AdaBoost Testing
final_decision_values = zeros(num_test, 1);
for t = 1:length(boosting_models)
    % SVM Part
    xsup = boosting_models{t}.svm.xsup;
    w = boosting_models{t}.svm.w;
    w0 = boosting_models{t}.svm.w0;
    kernel = boosting_models{t}.svm.kernel;
    kerneloption = boosting_models{t}.svm.kerneloption;
    svm_test_features = test_features * xsup';

    % KNN Part
    knn_model = boosting_models{t}.knn;
    knn_predicted_labels = zeros(num_test, 1);
    for j = 1:num_test
        distances = sum((knn_model.features - svm_test_features(j, :)).^2, 2);
        [~, nearest_index] = min(distances);
        knn_predicted_labels(j) = knn_model.labels(nearest_index);
    end
    final_decision_values = final_decision_values + alpha_values(t) * knn_predicted_labels;
end

% Calculate Performance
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

% Draw ROC Curve
[rocX, rocY, ~, AUC] = perfcurve(test_labels, final_decision_values, 1);
figure;
plot(rocX, rocY, 'b-', 'LineWidth', 2);
xlabel('False Positive Rate');
ylabel('True Positive Rate');
title(['ROC Curve (AUC = ', num2str(AUC), ')']);
grid on;
