clear; clc;

addpath('/Users/lewismcgrogan/Documents/MATLAB/CSC3067_Group_Project/CSC3067 Group Project/Codes/functions');

train_folder = '/Users/lewismcgrogan/Documents/MATLAB/CSC3067_Group_Project/CSC3067 Group Project/Data/images/train';
disp('Loading training data...');
[train_images, train_labels] = loadFaceImagesFromFolder(train_folder, 0);

train_labels(train_labels == 0) = -1;

% horizontal flip augmentation
disp('Applying horizontal flip augmentation...');
augmented_images = [train_images; fliplr(train_images)];
augmented_labels = [train_labels; train_labels];

% Use raw pixels as features
disp('Extracting raw pixel features (training set)...');
train_features = double(augmented_images); 

% K values
k_values = [1, 3, 5, 7, 9];

for i = 1:length(k_values)
    k = k_values(i);
    disp(['Training KNN classifier (K = ', num2str(k), ')...']);
    
    % Save model
    knn_model.k = k;
    knn_model.features = train_features;
    knn_model.labels = augmented_labels;
    model_path = ['Raw_Pixel_KNN_k', num2str(k), '_Model.mat'];
    save(model_path, 'knn_model');
    
    disp(['KNN model (K = ', num2str(k), ') trained and saved to file: ', model_path]);
end


% Test
clear; clc;

addpath('/Users/lewismcgrogan/Documents/MATLAB/CSC3067_Group_Project/CSC3067 Group Project/Codes/functions');

test_folder = '/Users/lewismcgrogan/Documents/MATLAB/CSC3067_Group_Project/CSC3067 Group Project/Data/images/test';
disp('Loading test data...');
[test_images, test_labels] = loadFaceImagesFromFolder(test_folder, 0);

test_labels(test_labels == 0) = -1;

% Use raw pixels as features
disp('Extracting raw pixel features (test set)...');
test_features = double(test_images); % Use raw pixels as features

% K values
k_values = [1, 3, 5, 7, 9];

% Test each KNN model for different K values
for i = 1:length(k_values)
    k = k_values(i);
    model_path = ['Raw_Pixel_KNN_k', num2str(k), '_Model.mat'];
    
    if ~isfile(model_path)
        error('KNN model file not found. Please ensure the model is trained and saved at: %s', model_path);
    end
    
    disp(['Loading KNN model (K = ', num2str(k), ')...']);
    load(model_path, 'knn_model');
    
    % Test KNN model
    disp(['Testing KNN model (K = ', num2str(k), ')...']);
    predicted_labels = zeros(size(test_labels));
    
    % Calculate and vote
    for j = 1:size(test_features, 1)
        distances = sqrt(sum((knn_model.features - test_features(j, :)).^2, 2));
        [sorted_distances, sorted_indices] = sort(distances);
        
        nearest_labels = knn_model.labels(sorted_indices(1:k));
        
        predicted_labels(j) = sign(sum(nearest_labels));
    end
    
    % Calculate accuracy
    accuracy = sum(predicted_labels == test_labels) / length(test_labels) * 100;
    disp(['KNN model (K = ', num2str(k), ') test accuracy: ', num2str(accuracy), '%']);
end
