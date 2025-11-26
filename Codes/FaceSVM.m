clear all;
close all;
addpath('SVM-KM');

sampling = 1; % Sampling rate for loading images
[images, labels] = loadFaceImages('face_train.cdataset', sampling); % Load training images and labels
height = 27; % Image height
width = 18; % Image width

num_images = size(images, 1); % Number of training images
hog_feature_size = length(hog_feature_vector(reshape(images(1, :), height, width))); % HOG feature size for one image

all_hog_features = zeros(num_images, hog_feature_size); % Matrix to hold HOG features for all images

for i = 1:num_images % Iterate through each image
    current_image_flat = images(i, :); % Flatten current image
    current_image = reshape(current_image_flat, height, width); % Reshape to original dimensions
    current_hog_features = hog_feature_vector(current_image); % Calculate HOG features
    all_hog_features(i, :) = current_hog_features; % Store HOG features in matrix
    
    if mod(i, sampling) == 0 % Display progress for every sampled image
        fprintf('Processed %d/%d images\n', i, num_images);
    end
end

model = fitcsvm(all_hog_features, labels); % Train SVM classifier with HOG features

[images_test, labels_test] = loadFaceImages('face_test.cdataset', sampling); % Load testing images and labels

num_test_images = size(images_test, 1); % Number of testing images
test_hog_features = zeros(num_test_images, hog_feature_size); % Matrix for test images' HOG features

for i = 1:num_test_images % Iterate through each test image
    current_test_image_flat = images_test(i, :); % Flatten test image
    current_test_image = reshape(current_test_image_flat, height, width); % Reshape to original dimensions
    current_test_hog_features = hog_feature_vector(current_test_image); % Calculate HOG features
    test_hog_features(i, :) = current_test_hog_features; % Store HOG features
    
    if mod(i, 10) == 0 % Display progress every 10 test images
        fprintf('Processed %d/%d test images\n', i, num_test_images);
    end
end

[predicted_labels, ~] = predict(model, test_hog_features); % Predict labels for test dataset
num_correct_predictions = sum(predicted_labels == labels_test); % Count correct predictions
accuracy = (num_correct_predictions / num_test_images) * 100; % Calculate accuracy

fprintf('Classifier accuracy: %.2f%%\n', accuracy); % Display accuracy
