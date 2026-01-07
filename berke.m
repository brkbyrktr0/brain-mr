clc; clear; close all;

dataPath = 'brain_tumor_dataset';
imds = imageDatastore(dataPath,'IncludeSubfolders',true,'LabelSource','foldernames');
imds.ReadFcn = @(f) imresize(im2gray(imread(f)),[128 128]);
[imdsTrain,imdsTest] = splitEachLabel(imds,0.8,'randomized');

augmenter = imageDataAugmenter('RandRotation',[-15 15],'RandXTranslation',[-10 10],'RandYTranslation',[-10 10],'RandXReflection',true);
augTrain = augmentedImageDatastore([128 128 1],imdsTrain,'DataAugmentation',augmenter);
augTest  = augmentedImageDatastore([128 128 1],imdsTest);

layers = [
    imageInputLayer([128 128 1])
    convolution2dLayer(3,8,'Padding','same')
    batchNormalizationLayer
    reluLayer
    maxPooling2dLayer(2,'Stride',2)
    convolution2dLayer(3,16,'Padding','same')
    batchNormalizationLayer
    reluLayer
    maxPooling2dLayer(2,'Stride',2)
    convolution2dLayer(3,32,'Padding','same')
    batchNormalizationLayer
    reluLayer
    fullyConnectedLayer(2)
    softmaxLayer
    classificationLayer];

options = trainingOptions('adam','InitialLearnRate',1e-4,'MaxEpochs',20,'MiniBatchSize',16,'Shuffle','every-epoch','ValidationData',augTest,'ValidationFrequency',10,'Plots','training-progress','Verbose',true);

trainedNet = trainNetwork(augTrain,layers,options);

YPred = classify(trainedNet,augTest);
YTest = imdsTest.Labels;
accuracy = mean(YPred==YTest)

confusionchart(YTest,YPred)

numImages = numel(imdsTest.Files);

for i = 1:numImages
    img = readimage(imdsTest,i);
    label = classify(trainedNet,img);

    imshow(img)
    title("Görsel "+i+" / "+numImages+" → Tahmin: "+string(label))
    pause(1); % 1 saniye bekler
end



2. Seçenek(Detaylı ve açıklamalı)


clc;
clear;
close all;

% -------------------------------
% 1. VERİ SETİ YÜKLEME
% -------------------------------

dataPath = 'brain_tumor_dataset';

imds = imageDatastore( ...
    dataPath, ...
    'IncludeSubfolders', true, ...
    'LabelSource', 'foldernames');

fprintf("Toplam görüntü sayısı: %d\n", numel(imds.Files));
disp(countEachLabel(imds));

% -------------------------------
% 2. GÖRÜNTÜ OKUMA ve ÖN İŞLEME
% -------------------------------

imds.ReadFcn = @(filename) preprocessImage(filename);

% -------------------------------
% 3. VERİ SETİNİN AYRILMASI
% -------------------------------

[imdsTrain, imdsTest] = splitEachLabel(imds, 0.8, 'randomized');

fprintf("Eğitim görüntüleri: %d\n", numel(imdsTrain.Files));
fprintf("Test görüntüleri  : %d\n", numel(imdsTest.Files));

% -------------------------------
% 4. VERİ ARTIRMA (DATA AUGMENTATION)
% -------------------------------

augmenter = imageDataAugmenter( ...
    'RandRotation', [-15 15], ...
    'RandXTranslation', [-10 10], ...
    'RandYTranslation', [-10 10], ...
    'RandXReflection', true);

augTrain = augmentedImageDatastore( ...
    [128 128 1], imdsTrain, ...
    'DataAugmentation', augmenter);

augTest = augmentedImageDatastore( ...
    [128 128 1], imdsTest);

% -------------------------------
% 5. CNN MODEL MİMARİSİ
% -------------------------------

layers = [

    imageInputLayer([128 128 1], 'Name', 'input')

    convolution2dLayer(3, 8, 'Padding', 'same', 'Name', 'conv_1')
    batchNormalizationLayer('Name', 'bn_1')
    reluLayer('Name', 'relu_1')
    maxPooling2dLayer(2, 'Stride', 2, 'Name', 'pool_1')

    convolution2dLayer(3, 16, 'Padding', 'same', 'Name', 'conv_2')
    batchNormalizationLayer('Name', 'bn_2')
    reluLayer('Name', 'relu_2')
    maxPooling2dLayer(2, 'Stride', 2, 'Name', 'pool_2')

    convolution2dLayer(3, 32, 'Padding', 'same', 'Name', 'conv_3')
    batchNormalizationLayer('Name', 'bn_3')
    reluLayer('Name', 'relu_3')

    fullyConnectedLayer(64, 'Name', 'fc_1')
    reluLayer('Name', 'relu_fc')

    fullyConnectedLayer(2, 'Name', 'fc_out')
    softmaxLayer('Name', 'softmax')
    classificationLayer('Name', 'output')
];

analyzeNetwork(layers)

% -------------------------------
% 6. EĞİTİM AYARLARI
% -------------------------------

options = trainingOptions('adam', ...
    'InitialLearnRate', 1e-4, ...
    'MaxEpochs', 25, ...
    'MiniBatchSize', 16, ...
    'Shuffle', 'every-epoch', ...
    'ValidationData', augTest, ...
    'ValidationFrequency', 10, ...
    'Verbose', true, ...
    'Plots', 'training-progress');

% -------------------------------
% 7. MODEL EĞİTİMİ
% -------------------------------

trainedNet = trainNetwork(augTrain, layers, options);

save('trainedBrainTumorCNN.mat', 'trainedNet');

% -------------------------------
% 8. MODEL TESTİ ve BAŞARI ÖLÇÜMÜ
% -------------------------------

YPred = classify(trainedNet, augTest);
YTrue = imdsTest.Labels;

accuracy = mean(YPred == YTrue);
fprintf("Test Doğruluğu (Accuracy): %.2f %%\n", accuracy*100);

% -------------------------------
% 9. CONFUSION MATRIX
% -------------------------------

figure;
confusionchart(YTrue, YPred);
title('Confusion Matrix');

% -------------------------------
% 10. PRECISION - RECALL - F1
% -------------------------------

confMat = confusionmat(YTrue, YPred);

TP = confMat(2,2);
FP = confMat(1,2);
FN = confMat(2,1);

precision = TP / (TP + FP);
recall    = TP / (TP + FN);
f1score   = 2 * (precision * recall) / (precision + recall);

fprintf("Precision: %.3f\n", precision);
fprintf("Recall   : %.3f\n", recall);
fprintf("F1-Score : %.3f\n", f1score);

% -------------------------------
% 11. TÜM TEST GÖRSELLERİNİ TEK TEK GÖSTERME
% -------------------------------

numImages = numel(imdsTest.Files);

figure;
for i = 1:numImages

    img = readimage(imdsTest, i);
    predictedLabel = classify(trainedNet, img);

    imshow(img);
    title("Görsel " + i + "/" + numImages + ...
          " → Tahmin: " + string(predictedLabel));
    pause(0.8);

end

% ================================
%  YARDIMCI FONKSİYON
% ================================

function imgOut = preprocessImage(filename)

    img = imread(filename);

    if size(img,3) == 3
        img = rgb2gray(img);
    end

    img = imresize(img, [128 128]);
    img = im2single(img);

    imgOut = img;
end
