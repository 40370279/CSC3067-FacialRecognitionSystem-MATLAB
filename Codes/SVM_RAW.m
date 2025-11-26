clear; clc;

addpath('/Users/lewismcgrogan/Documents/MATLAB/CSC3067_Group_Project/CSC3067 Group Project/Codes/functions');
addpath('/Users/lewismcgrogan/Documents/MATLAB/CSC3067_Group_Project/CSC3067 Group Project/SVM-KM');

train_folder = '/Users/lewismcgrogan/Documents/MATLAB/CSC3067_Group_Project/CSC3067 Group Project/Data/images/train';
disp('Loading training data...');
[train_images, train_labels] = loadFaceImagesFromFolder(train_folder, 0);

train_labels(train_labels == 0) = -1;

% horizontal flip
disp('Applying horizontal flip augmentation (training set)...');
augmented_images = [train_images; fliplr(train_images)];
augmented_labels = [train_labels; train_labels];

% Use raw pixel values
disp('Extracting raw pixel features (training set)...');
train_features = double(augmented_images); % Using raw pixel values as features

% Manually set KernelScale(comapring to estimated)
kernelScale = 1.0;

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
save('SVM_RawPixel_Augmented_Model.mat', 'svm_model');
disp('SVM model trained and saved!');

clear; clc;

addpath('/Users/lewismcgrogan/Documents/MATLAB/CSC3067_Group_Project/CSC3067 Group Project/Codes/functions');
addpath('/Users/lewismcgrogan/Documents/MATLAB/CSC3067_Group_Project/CSC3067 Group Project/SVM-KM');

test_folder = '/Users/lewismcgrogan/Documents/MATLAB/CSC3067_Group_Project/CSC3067 Group Project/Data/images/test';
disp('Loading testing data...');
[test_images, test_labels] = loadFaceImagesFromFolder(test_folder, 0);

test_labels(test_labels == 0) = -1;

% horizontal flip
disp('Applying horizontal flip augmentation (testing set)...');
augmented_test_images = [test_images; fliplr(test_images)];
augmented_test_labels = [test_labels; test_labels];

% Use raw pixels
disp('Extracting raw pixel features (testing set)...');
test_features = double(augmented_test_images); 

% Load trained SVM model
model_path = 'SVM_RawPixel_Augmented_Model.mat';
if ~isfile(model_path)
    error('SVM model file not found. Please make sure it is trained and saved at: %s', model_path);
end
disp('Loading SVM model...');
load(model_path, 'svm_model');

% Classify using SVM model
disp('Testing SVM model...');
predicted_labels = zeros(size(augmented_test_labels));

for i = 1:size(test_features, 1)
    
    current_feature = test_features(i, :);
    
    kernel_values = svmkernel(current_feature, svm_model.param.kernel, svm_model.param.kerneloption, svm_model.xsup);
    decision_value = kernel_values * svm_model.w + svm_model.w0;
    
    predicted_labels(i) = sign(decision_value); % Greater than 0 is +1, less than 0 is -1
end

% Calculate accuracy
accuracy = sum(predicted_labels == augmented_test_labels) / length(augmented_test_labels) * 100;
disp(['Testing set accuracy: ', num2str(accuracy), '%']);
