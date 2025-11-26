clear; clc;

addpath('C:\Users\a\Desktop\CSC3067 Group Project\Codes\functions');
addpath('C:\Users\a\Desktop\CSC3067 Group Project\SVM-KM');

train_folder = 'C:\Users\a\Desktop\CSC3067 Group Project\Data\images';
[train_images, train_labels] = loadFaceImagesFromFolder(train_folder, 0);

train_labels(train_labels == 0) = -1;

% augmented
disp('left right inverse augmented ');
augmented_images = [train_images; fliplr(train_images)];
augmented_labels = [train_labels; train_labels];

% HOG
height = 27; width = 18;
num_train = size(augmented_images, 1);
hog_feature_size = length(hog_feature_vector(reshape(augmented_images(1, :), [height, width])));
train_features = zeros(num_train, hog_feature_size);

for i = 1:num_train
    current_image = reshape(augmented_images(i, :), [height, width]);
    train_features(i, :) = hog_feature_vector(current_image);
end

save('hog_feature_size.mat', 'hog_feature_size');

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