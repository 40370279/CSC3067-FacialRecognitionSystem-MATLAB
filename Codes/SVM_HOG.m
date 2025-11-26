clear; clc;

addpath('/Users/lewismcgrogan/Documents/MATLAB/CSC3067_Group_Project/CSC3067 Group Project/Codes/functions');
addpath('/Users/lewismcgrogan/Documents/MATLAB/CSC3067_Group_Project/CSC3067 Group Project/SVM-KM');

train_folder = '/Users/lewismcgrogan/Documents/MATLAB/CSC3067_Group_Project/CSC3067 Group Project/Data/images/train';
disp('Loading training data...');
[train_images, train_labels] = loadFaceImagesFromFolder(train_folder, 0);

train_labels(train_labels == 0) = -1;

% horizontal flip augmentation
disp('Applying horizontal flip augmentation...');
augmented_images = [train_images; fliplr(train_images)];
augmented_labels = [train_labels; train_labels];

% Extract HOG features
disp('Extracting HOG features (training set)...');
height = 27; width = 18;
num_train = size(augmented_images, 1);
hog_feature_size = length(hog_feature_vector(reshape(augmented_images(1, :), [height, width])));
train_features = zeros(num_train, hog_feature_size);

for i = 1:num_train
    current_image = reshape(augmented_images(i, :), [height, width]);
    train_features(i, :) = hog_feature_vector(current_image);
    if mod(i, 10) == 0
        fprintf('Processed %d/%d training images...\n', i, num_train);
    end
end

% Estimate KernelScale
disp('Estimating KernelScale...');
kernelScale = estimateKernelScale(train_features);

% Define SVM parameters
lambda = 1e-5; 
kernel = 'gaussian'; 
kerneloption = kernelScale;

% Train
disp('Training SVM model...');
[xsup, w, w0] = svmclassL2(train_features, augmented_labels, Inf, lambda, kernel, kerneloption);

% Save
svm_model.xsup = xsup;
svm_model.w = w;
svm_model.w0 = w0;
svm_model.param.kernel = kernel;
svm_model.param.kerneloption = kerneloption;
save('SVMclassL2-AutoKernelScale-Augmented-Model.mat', 'svm_model');
disp('SVM model trained and saved!');

clear; clc;

addpath('/Users/lewismcgrogan/Documents/MATLAB/CSC3067_Group_Project/CSC3067 Group Project/Codes/functions');
addpath('/Users/lewismcgrogan/Documents/MATLAB/CSC3067_Group_Project/CSC3067 Group Project/SVM-KM');

test_folder = '/Users/lewismcgrogan/Documents/MATLAB/CSC3067_Group_Project/CSC3067 Group Project/Data/images/test';
disp('Loading testing data...');
[test_images, test_labels] = loadFaceImagesFromFolder(test_folder, 0);

test_labels(test_labels == 0) = -1;

% horizontal flip augmentation
disp('Applying horizontal flip augmentation...');
augmented_test_images = [test_images; fliplr(test_images)];
augmented_test_labels = [test_labels; test_labels];

% Extract HOG features
disp('Extracting HOG features (testing set)...');
height = 27; width = 18;
num_test = size(augmented_test_images, 1);
hog_feature_size = length(hog_feature_vector(reshape(augmented_test_images(1, :), [height, width])));
test_features = zeros(num_test, hog_feature_size);

for i = 1:num_test
    current_image = reshape(augmented_test_images(i, :), [height, width]);
    test_features(i, :) = hog_feature_vector(current_image);
    if mod(i, 10) == 0
        fprintf('Processed %d/%d testing images...\n', i, num_test);
    end
end

% Load trained SVM model
model_path = 'SVMclassL2-AutoKernelScale-Augmented-Model.mat';
if ~isfile(model_path)
    error('SVM model file not found. Please ensure it is trained and saved at: %s', model_path);
end
disp('Loading SVM model...');
load(model_path, 'svm_model');

% Classify using SVM model
disp('Testing SVM model...');
predicted_labels = zeros(num_test, 1);

for i = 1:num_test
    current_feature = test_features(i, :);
    
    kernel_values = svmkernel(current_feature, svm_model.param.kernel, svm_model.param.kerneloption, svm_model.xsup);
    decision_value = kernel_values * svm_model.w + svm_model.w0; % Calculate decision value
    
    predicted_labels(i) = sign(decision_value); % Greater than 0 is +1, less than 0 is -1
end

% Calculate accuracy
accuracy = sum(predicted_labels == augmented_test_labels) / num_test * 100;
disp(['Testing set accuracy: ', num2str(accuracy), '%']);
