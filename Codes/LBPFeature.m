clear all;
close all;

% Loading
sampling = 1; 
[train_images, train_labels] = loadFaceImages('face_train.cdataset', sampling);
[test_images, test_labels] = loadFaceImages('face_test.cdataset', sampling); 

height = 27; 
width = 18;

% Function to compute manual LBP
function lbp_hist = compute_manual_lbp(img)
    [rows, cols] = size(img);
    lbp = zeros(rows - 2, cols - 2, 'uint8'); % Reduced size to avoid boundary pixels
    
    % Efficient computation of LBP using a weight matrix
    for i = 2:rows-1
        for j = 2:cols-1
            % Extract 3x3 neighborhood
            neighborhood = img(i-1:i+1, j-1:j+1);
            center = neighborhood(2, 2); % Center pixel value
            
            % Compare neighborhood with the center pixel
            binary_pattern = uint8(neighborhood >= center); % Convert logical to uint8
            binary_pattern(2, 2) = 0; % Exclude the center pixel
            
            % Predefined weights for LBP
            weights = uint8([128, 64, 32; 1, 0, 16; 2, 4, 8]);
            lbp(i-1, j-1) = sum(binary_pattern .* weights, 'all'); % Weighted sum
        end
    end
    
    % Compute normalized histogram of LBP values
    lbp_hist = histcounts(lbp(:), 0:256, 'Normalization', 'probability');
end

% Preallocate feature matrices
num_train_images = size(train_images, 1);
num_test_images = size(test_images, 1);
example_image = reshape(train_images(1, :), height, width);
lbp_features_example = compute_manual_lbp(example_image);
lbp_feature_size = length(lbp_features_example);
train_features = zeros(num_train_images, lbp_feature_size);
test_features = zeros(num_test_images, lbp_feature_size);

% Extract LBP features for training data
fprintf('Extracting manual LBP features for training data...\n');
parfor i = 1:num_train_images % Use parallel processing for efficiency
    current_image = reshape(train_images(i, :), height, width);
    train_features(i, :) = compute_manual_lbp(current_image);
end

% Extract LBP features for testing data
fprintf('Extracting manual LBP features for testing data...\n');
parfor i = 1:num_test_images % Use parallel processing for efficiency
    current_image = reshape(test_images(i, :), height, width);
    test_features(i, :) = compute_manual_lbp(current_image);
end

% Train a simple SVM classifier
fprintf('Training SVM...\n');
model = fitcsvm(train_features, train_labels, 'KernelFunction', 'linear');

% Predict on the test set
fprintf('Predicting test labels...\n');
predicted_labels = predict(model, test_features);

% Calculate accuracy
accuracy = sum(predicted_labels == test_labels) / num_test_images * 100;
fprintf('Accuracy on test data: %.2f%%\n', accuracy);
