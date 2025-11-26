clear all;
close all;

% Load training and testing data
sampling = 1; % Sampling rate for loading images
[train_images, train_labels] = loadFaceImages('face_train.cdataset', sampling); % Load training images and labels
[test_images, test_labels] = loadFaceImages('face_test.cdataset', sampling); % Load testing images and labels

height = 27; % Image height
width = 18; % Image width

% Edge feature extraction for training data
num_train_images = size(train_images, 1);
edge_feature_size = height * width; % Edge feature size (flattened binary edge map)
train_edge_features = zeros(num_train_images, edge_feature_size);

for i = 1:num_train_images
    current_image = reshape(train_images(i, :), height, width); % Reshape to original dimensions
    current_edges = edge(current_image, 'Canny'); % Perform edge detection using Canny method
    train_edge_features(i, :) = current_edges(:)'; % Flatten and store edge features
end

% Edge feature extraction for testing data
num_test_images = size(test_images, 1);
test_edge_features = zeros(num_test_images, edge_feature_size);

for i = 1:num_test_images
    current_image = reshape(test_images(i, :), height, width); % Reshape to original dimensions
    current_edges = edge(current_image, 'Canny'); % Perform edge detection
    test_edge_features(i, :) = current_edges(:)'; % Flatten and store edge features
end

% Train SVM on edge features
fprintf('Training SVM...\n');
model = fitcsvm(train_edge_features, train_labels, 'KernelFunction', 'linear', 'BoxConstraint', 1);

% Predict using SVM
fprintf('Predicting test labels...\n');
predicted_labels = predict(model, test_edge_features);

% Calculate accuracy
accuracy = sum(predicted_labels == test_labels) / num_test_images * 100;
fprintf('Accuracy on test data: %.2f%%\n', accuracy); 
