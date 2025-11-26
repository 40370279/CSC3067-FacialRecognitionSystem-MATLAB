clear; clc;

addpath('/Users/lewismcgrogan/Documents/MATLAB/CSC3067_Group_Project/CSC3067 Group Project/Codes/functions');

train_folder = '/Users/lewismcgrogan/Documents/MATLAB/CSC3067_Group_Project/CSC3067 Group Project/Data/images/train';
disp('Loading training data...');
[train_images, train_labels] = loadFaceImagesFromFolder(train_folder, 0);

% horizontal flip
disp('Applying horizontal flip augmentation...');
augmented_images = [train_images; fliplr(train_images)];
augmented_labels = [train_labels; train_labels];

% Extract Edge features
disp('Extracting Edge features (augmented training set)...');
height = 27; width = 18;
num_train = size(augmented_images, 1);
edge_feature_size = height * width; % Edge feature size
train_features = zeros(num_train, edge_feature_size);

for i = 1:num_train
    current_image = reshape(augmented_images(i, :), [height, width]);
    current_edge = edge(current_image, 'Canny'); % Use Canny edge detection
    train_features(i, :) = current_edge(:)';
    if mod(i, 10) == 0
        fprintf('Processed %d/%d training images...\n', i, num_train);
    end
end

% K values
k_values = [1, 3, 5, 7, 9];

% Train KNN models for each K value
for k = k_values
    disp(['Training KNN model (augmented data, K = ', num2str(k), ')...']);
    
    % Save model
    model.k = k;
    model.features = train_features;
    model.labels = augmented_labels;
    
    model_path = ['./KNN_Edge_Augmented_k', num2str(k), '_Model.mat'];
    save(model_path, 'model');
    disp(['KNN model (K = ', num2str(k), ') trained and saved to file: ' model_path]);
end

% Test
clear; clc;

addpath('/Users/lewismcgrogan/Documents/MATLAB/CSC3067_Group_Project/CSC3067 Group Project/Codes/functions');

test_folder = '/Users/lewismcgrogan/Documents/MATLAB/CSC3067_Group_Project/CSC3067 Group Project/Data/images/test';

disp('Loading test data...');
[test_images, test_labels] = loadFaceImagesFromFolder(test_folder, 0);

% Extract Edge features
disp('Extracting Edge features (test set)...');
height = 27; width = 18;
num_test = size(test_images, 1);
edge_feature_size = height * width;
test_features = zeros(num_test, edge_feature_size);

for i = 1:num_test
    current_image = reshape(test_images(i, :), [height, width]);
    current_edge = edge(current_image, 'Canny');
    test_features(i, :) = current_edge(:)';
    if mod(i, 10) == 0
        fprintf('Processed %d/%d test images...\n', i, num_test);
    end
end

% different K values
k_values = [1, 3, 5, 7, 9];

% Test each KNN model for different K values
for k = k_values
    model_path = ['./KNN_Edge_Augmented_k', num2str(k), '_Model.mat'];
    
    if ~isfile(model_path)
        error('KNN model file not found. Please ensure the model is trained and saved at: %s', model_path);
    end
    
    disp(['Loading KNN model (K = ', num2str(k), ')...']);
    load(model_path, 'model');
    
    % Classify using KNN
    disp(['Testing KNN model (K = ', num2str(k), ')...']);
    predicted_labels = zeros(num_test, 1);
    
    for i = 1:num_test
       
        distances = sum((model.features - test_features(i, :)).^2, 2);
        
        [~, sorted_indices] = sort(distances);
        nearest_indices = sorted_indices(1:k);
        
        nearest_labels = model.labels(nearest_indices);
        predicted_labels(i) = mode(nearest_labels);
    end
    
    % Calculate accuracy
    accuracy = sum(predicted_labels == test_labels) / num_test * 100;
    disp(['KNN model (K = ', num2str(k), ') test accuracy: ', num2str(accuracy), '%']);
end
