clear; clc;

% Add necessary paths
addpath('/Users/lewismcgrogan/Documents/MATLAB/CSC3067_Group_Project/CSC3067 Group Project/Codes/functions');
addpath('/Users/lewismcgrogan/Documents/MATLAB/CSC3067_Group_Project/CSC3067 Group Project/SVM-KM');

% Load training data
train_folder = '/Users/lewismcgrogan/Documents/MATLAB/CSC3067_Group_Project/CSC3067 Group Project/Data/images/train';
[train_images, train_labels] = loadFaceImagesFromFolder(train_folder, 0);

% Convert labels for binary classification
train_labels(train_labels == 0) = -1;

% Augment data: Flip images horizontally
augmented_images = [train_images; fliplr(train_images)];
augmented_labels = [train_labels; train_labels];

% Gabor feature extraction
height = 27; % Image height
width = 18;  % Image width
num_train = size(augmented_images, 1);

% Gabor parameters
wavelength = 4; % Wavelength of sinusoidal component
orientation = 0:45:135; % Orientations in degrees
num_features = height * width * length(orientation);
train_features = zeros(num_train, num_features);

for i = 1:num_train
    current_image = reshape(augmented_images(i, :), [height, width]);
    gabor_features = [];
    
    % Apply Gabor filters for each orientation
    for j = 1:length(orientation)
        gaborFilter = gabor(wavelength, orientation(j));
        gaborMag = imgaborfilt(current_image, gaborFilter);
        gabor_features = [gabor_features, gaborMag(:)'];
    end
    
    if size(gabor_features, 2) ~= num_features
        error('Gabor feature size mismatch. Check filter parameters or image dimensions.');
    end
    
    train_features(i, :) = gabor_features(:)'; % Ensure features are concatenated correctly
end

% Check for invalid data in training labels or features
if any(isnan(train_features(:))) || any(isnan(augmented_labels))
    error('Training features or labels contain NaN values. Please check the dataset.');
end

% Train Adaboost classifier
disp('Training Adaboost classifier...');
num_weak_classifiers = 50; % Number of weak learners
boosted_model = fitcensemble(train_features, augmented_labels, 'Method', 'AdaBoostM1', 'NumLearningCycles', num_weak_classifiers);

% Save the model and features
save('adaboost_gabor_model.mat', 'boosted_model');
save('gabor_features.mat', 'train_features', 'augmented_labels');

% Testing pipeline
% Load test data
test_folder = '/Users/lewismcgrogan/Documents/MATLAB/CSC3067_Group_Project/CSC3067 Group Project/Data/images/test'; % Update with your path
[test_images, test_labels] = loadFaceImagesFromFolder(test_folder, 0);

% Convert labels
test_labels(test_labels == 0) = -1;

% Extract Gabor features for test data
num_test = size(test_images, 1);
test_features = zeros(num_test, num_features);

for i = 1:num_test
    current_image = reshape(test_images(i, :), [height, width]);
    gabor_features = [];
    
    for j = 1:length(orientation)
        gaborFilter = gabor(wavelength, orientation(j));
        gaborMag = imgaborfilt(current_image, gaborFilter);
        gabor_features = [gabor_features, gaborMag(:)'];
    end
    
    if size(gabor_features, 2) ~= num_features
        error('Gabor feature size mismatch in test data. Check filter parameters or image dimensions.');
    end
    
    test_features(i, :) = gabor_features(:)'; % Ensure features are concatenated correctly
end

% Check for invalid data in test labels or features
if any(isnan(test_features(:))) || any(isnan(test_labels))
    error('Test features or labels contain NaN values. Please check the dataset.');
end

% Predict and evaluate
predicted_labels = predict(boosted_model, test_features);

% Calculate accuracy
accuracy = sum(predicted_labels == test_labels) / length(test_labels);

if isnan(accuracy)
    error('Accuracy calculation resulted in NaN. Ensure input data and labels are correct.');
else
    fprintf('Test Accuracy: %.2f%%\n', accuracy * 100);
end

