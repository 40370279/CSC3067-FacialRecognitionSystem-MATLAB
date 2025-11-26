clear all;
close all;

% Load training and testing data
sampling = 1; % Sampling rate for loading images
[train_images, train_labels] = loadFaceImages('face_train.cdataset', sampling); % Load training images and labels
[test_images, test_labels] = loadFaceImages('face_test.cdataset', sampling); % Load testing images and labels

height = 27; % Image height
width = 18; % Image width

% Function to compute Fourier features
function features = compute_fourier_features(img)
    F = abs(fft2(img)); % Compute 2D Fourier Transform
    F_shift = fftshift(F); % Shift zero frequency component to center
    log_spectrum = log(1 + F_shift); % Log transform for better feature scaling
    features = histcounts(log_spectrum(:), 256, 'Normalization', 'probability'); % Histogram as feature vector
end

% Determine feature size using an example image
example_image = reshape(train_images(1, :), height, width);
fourier_features_example = compute_fourier_features(example_image);
fourier_feature_size = length(fourier_features_example);

% Initialize feature matrices
num_train_images = size(train_images, 1);
num_test_images = size(test_images, 1);
train_features = zeros(num_train_images, fourier_feature_size);
test_features = zeros(num_test_images, fourier_feature_size);

% Extract Fourier features for training data
fprintf('Extracting Fourier features for training data...\n');
parfor i = 1:num_train_images % Use parallel processing for efficiency
    current_image = reshape(train_images(i, :), height, width);
    train_features(i, :) = compute_fourier_features(current_image);
end

% Extract Fourier features for testing data
fprintf('Extracting Fourier features for testing data...\n');
parfor i = 1:num_test_images % Use parallel processing for efficiency
    current_image = reshape(test_images(i, :), height, width);
    test_features(i, :) = compute_fourier_features(current_image);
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
