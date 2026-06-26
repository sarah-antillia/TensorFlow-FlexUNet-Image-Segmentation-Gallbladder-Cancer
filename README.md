<h2>TensorFlow-FlexUNet-Image-Segmentation-Gallbladder-Cancer (2026/06/26)</h2>

Sarah T. Arai<br>
Software Laboratory antillia.com<br>
<br>
This is the first experiment of Image Segmentation for <b>Gallbladder-Cancer</b>,
 based on our 
 <a href="https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Model">
TensorFlowFlexUNet Model</a> (TensorFlow Flexible UNet Image Segmentation Model for Multiclass) 
and a 512x512 pixels PNG 
<a href="https://drive.google.com/file/d/1GnPaJxfX0cAg2Yp30r7jYjpKGVi7Ojot/view?usp=sharing">
Gallbladder-Cancer-ImageMask-Dataset.zip 
</a> with colorized masks (<a href="https://creativecommons.org/licenses/by-nc-sa/4.0/">CC BY-NC-SA 4.0</a>), 
which was derived by us from <br><br> 
<a href="https://www.kaggle.com/datasets/nityajitani/gallbladder-cancer-gbc-image-dataset">
<b>
Gallbladder Cancer (GBC) Image Dataset</b>
</a> by nitya jitani.
<br>
<br>
<hr>
<b>Actual Image Segmentation for Gallbladder-Cancer Images of 512x512 pixels</b><br>
As shown below, the inferred masks predicted by our segmentation model trained on the 
PNG dataset appear similar to the ground truth masks, but in the second case failed to 
segment <b>red</b> Gallbladder Mass and <b>mazenta</b> Node regions. <br><br>
<a href="#color-class-mapping-table">Color class mapping table</a>
<br>
<table>
<tr>
<th>Input: image</th>
<th>Mask (ground_truth)</th>
<th>Prediction: inferred_mask</th>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Gallbladder-Cancer/mini_test/images/17042.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Gallbladder-Cancer/mini_test/masks/17042.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Gallbladder-Cancer/mini_test_output/17042.png" width="320" height="auto"></td>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Gallbladder-Cancer/mini_test/images/17271.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Gallbladder-Cancer/mini_test/masks/17271.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Gallbladder-Cancer/mini_test_output/17271.png" width="320" height="auto"></td>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Gallbladder-Cancer/mini_test/images/18439.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Gallbladder-Cancer/mini_test/masks/18439.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Gallbladder-Cancer/mini_test_output/18439.png" width="320" height="auto"></td>
</tr>
</table>
<hr>
<h3>1. Dataset Citation</h3>
The dataset used here was derived from <br><br> 
<a href="https://www.kaggle.com/datasets/nityajitani/gallbladder-cancer-gbc-image-dataset">
<b>
Gallbladder Cancer (GBC) Image Dataset</b>
</a> by nitya jitani.
<br><br>
The following description  was taken from the above web site.
<br>
<br>
<b>About Dataset</b><br>
The GBC_Dataset contains abdominal CT image slices acquired from 251 patients, including 151 
patients diagnosed with Gallbladder Cancer (GBC) and 100 patients with a healthy normal gallbladder. <br>
The original CT scans were collected from Dr. B. Borooah Cancer Institute, Guwahati, Assam, India, 
and subsequently processed to generate image-level and pixel-level annotations for deep learning applications.
<br><br>
The dataset comprises a total of 10,002 CT image slices organized into two main folders: Train and Test. 
Each of these folders contains three subfolders:
<br><br>
*INPUT: Original CT image slices in PNG format.<br>
*GT: Expert-annotated ground-truth segmentation masks in PNG format.<br>
*MASK: Text files containing image-level label annotations corresponding to each CT image.
<br><br>
All files follow a consistent naming convention across the INPUT, GT, and MASK folders, allowing direct mapping between an image, 
its segmentation mask, and its associated label file.
<br><br>
The segmentation masks support multi-class annotation of gallbladder cancer and related abnormalities. 
The dataset includes the following labels:
<ul>
<li>0: Background</li>
<li>1: Gallbladder Mass</li>
<li>2: Gallbladder Wall Thickening</li>
<li>3: Liver Infiltration</li>
<li>4: Metastasis</li>
<li>5: Ascites</li>
<li>6: Nodes</li>
<li>7: Gallstone</li>
<li>8: Normal Gallbladder</li>
</ul>
The dataset is intended to facilitate research in medical image analysis, particularly for 
automated gallbladder cancer detection, classification, segmentation, grading, and prognosis prediction. It can be used to develop and evaluate machine learning and deep learning models for distinguishing malignant and normal gallbladder cases, identifying tumor subtypes, 
and segmenting disease-specific regions from CT images.
<br>
This dataset is provided solely for research and educational purposes. 
Users of the dataset are requested to appropriately acknowledge and cite the original source in any publications, 
presentations, or derivative works resulting from its use.
<br><br>
<b>License</b><br>
<a href="https://creativecommons.org/licenses/by-nc-sa/4.0/">CC BY-NC-SA 4.0</a>
<br><br>
<h3>
2 Gallbladder-Cancer ImageMask Dataset
</h3>
<h4>2.1 Download ImageMask Dataset</h4>
 If you would like to train this Gallbladder-Cancer Segmentation model by yourself,
 please download the dataset from the google drive 
<a href="https://drive.google.com/file/d/1GnPaJxfX0cAg2Yp30r7jYjpKGVi7Ojot/view?usp=sharing">
Gallbladder-Cancer-ImageMask-Dataset.zip
</a> (<a href="https://creativecommons.org/licenses/by-nc-sa/4.0/">CC BY-NC-SA 4.0</a>), 
which was derived by us from <br><br> , 
expand the downloaded dataset, and put it under <b>./dataset</b> folder to be:
<pre>
./dataset
└─Gallbladder-Cancer
    ├─test
    │   ├─images
    │   └─masks
    ├─train
    │   ├─images
    │   └─masks
    └─valid
        ├─images
        └─masks
</pre>
<br>
<b>Gallbladder-Cancer Statistics</b><br>
<img src ="./projects/TensorFlowFlexUNet/Gallbladder-Cancer/Gallbladder-Cancer_Statistics.png" width="512" height="auto"><br>
<br>
As shown above, the number of images of train and valid datasets is large enough to use for a training set of our segmentation model.
<br>
<br>
<h4>2.2 ImageMask Dataset Derivation</h4>
The folder structure of <b>Gallbladder-Cancer</b> dataset is the following.<br>
<pre>
./GBC_dataset
    ├─Test
    │   ├─GT
    │   │  ├─1_1.png
...
    │       └─243_7.png    
    │   ├─INP
    │   │  ├─1_1.png
...
    │       └─243_7.png     
    │   ├─LABEL
    │   │  ├─1_1.txt
...
    │       └─243_7.txt     
    └─Train
        ├─GT
        │  ├─1_0.png
...
            └─243_19.png    
        ├─INP
        │  ├─1_1.png
...
            └─243_19.png     
        └─LABEL
            ├─1_1.txt
...
            └─243_19.txt      
</pre>
<b>Step 1</b><br>
We used a simple Python script and the following color-class-mapping table to generatea a 512x512 pixels PNG master dataset 
with colorized masks from all pairs of image files in <b>INP</b> folder and 
their corresponding mask files in <b>GT</b> folder in <b>Train</b> folder.<br><br>
<a id="color-class-mapping-table"><b>Gallbladder-Cancer color class mapping table</b></a>
<br> 
<table border=1 style='border-collapse:collapse;' cellpadding='5'>
<tr><th>Indexed Color</th><th>Color</th><th>RGB</th><th>Class</th></tr>
<tr><td>0</td><td with='80' height='auto'><img src='./color_class_mapping/Background.png' widith='40' height='25'></td><td>(0, 0, 0)</td><td>Background</td></tr>
<tr><td>1</td><td with='80' height='auto'><img src='./color_class_mapping/Gallbladder Mass.png' widith='40' height='25'></td><td>(2255, 40, 40)</td><td>Gallbladder Mass</td></tr>
<tr><td>2</td><td with='80' height='auto'><img src='./color_class_mapping/Gallbladder Wall Thickening.png' widith='40' height='25'></td><td>(40, 255, 40)</td><td>Gallbladder Wall Thickening</td></tr>
<tr><td>3</td><td with='80' height='auto'><img src='./color_class_mapping/Liver Infiltration.png' widith='40' height='25'></td><td>(40, 40, 255)</td><td>Liver Infiltration</td></tr>
<tr><td>4</td><td with='80' height='auto'><img src='./color_class_mapping/Metastasis.png' widith='40' height='25'></td><td>(255, 255, 40)</td><td>Metastasis</td></tr>
<tr><td>5</td><td with='80' height='auto'><img src='./color_class_mapping/Ascites.png' widith='40' height='25'></td><td>(40, 255, 255)</td><td>Ascites</td></tr>
<tr><td>6</td><td with='80' height='auto'><img src='./color_class_mapping/Nodes.png' widith='40' height='25'></td><td>(255, 40, 255)</td><td>Nodes</td></tr>
<tr><td>7</td><td with='80' height='auto'><img src='./color_class_mapping/Gallstone.png' widith='40' height='25'></td><td>(100, 100, 100)</td><td>Gallstone</td></tr>
<tr><td>8</td><td with='80' height='auto'><img src='./color_class_mapping/Normal Gallbladder.png' widith='40' height='25'></td><td>(255, 255, 255)</td><td>Normal Gallbladder</td></tr>
</table>
<br>
<h4>2.3 Image and Mask samples</h4>
<b>Train sample images</b><br>
<img src="./projects/TensorFlowFlexUNet/Gallbladder-Cancer/asset/train_images_sample.png" width="1024" height="auto">
<br>
<b>Train sample masks</b><br>
<img src="./projects/TensorFlowFlexUNet/Gallbladder-Cancer/asset/train_masks_sample.png" width="1024" height="auto">
<br>
<br>
<h3>
3 Train TensorFlowFlexUNet Model
</h3>
 We trained Gallbladder-Cancer TensorFlowFlexUNet Model by using the following
<a href="./projects/TensorFlowFlexUNet/Gallbladder-Cancer/train_eval_infer.config"> <b>train_eval_infer.config</b></a> file. <br>
Please move to ./projects/TensorFlowFlexUNet/Gallbladder-Cancer and run the following bat file.<br>
<pre>
>1.train.bat
</pre>
, which simply runs the following command.<br>
<pre>
>python ../../../src/TensorFlowFlexUNetTrainer.py ./train_eval_infer.config
</pre>
<hr>

<b>Model parameters</b><br>
Defined a small <b>base_filters = 16 </b> and large <b>base_kernels = (11,11)</b> for the first Conv Layer of Encoder Block of 
<a href="./src/TensorFlowFlexUNet.py">TensorFlowFlexUNet.py</a> 
and a large <b>num_layers = 8</b> (including a bridge between Encoder and Decoder Blocks).
<pre>
[model]
;You may specify your own UNet class derived from our TensorFlowFlexModel
model         = "TensorFlowFlexUNet"
generator     =  False
image_width    = 512
image_height   = 512
image_channels = 3
num_classes    = 9

base_filters   = 16
base_kernels   = (11,11)
num_layers     = 8
dropout_rate   = 0.05
dilation       = (1,1)
</pre>
<b>Learning rate</b><br>
Defined a very small learning rate.  
<pre>
[model]
learning_rate  = 0.00007
</pre>
<b>Loss and metrics functions</b><br>
Specified "categorical_crossentropy" and <a href="./src/dice_coef_multiclass.py">"dice_coef_multiclass"</a>.<br>
<pre>
[model]
loss           = "categorical_crossentropy"
metrics        = ["dice_coef_multiclass"]
</pre>
<b>Dataset class</b><br>
Specifed <a href="./src/ImageCategorizedMaskDataset.py">ImageCategorizedMaskDataset</a> class.<br>
<pre>
[dataset]
class_name    = "ImageCategorizedMaskDataset"
</pre>
<br>
<b>Learning rate reducer callback</b><br>
Enabled learing_rate_reducer callback, and a small reducer_patience.
<pre> 
[train]
learning_rate_reducer = True
reducer_factor     = 0.5
reducer_patience   = 4
</pre>
<b>Early stopping callback</b><br>
Enabled early stopping callback with patience parameter.
<pre>
[train]
patience      = 10
</pre>

<b>RGB Color map</b><br>
rgb color map dict for Gallbladder-Cancer 1+8 classes.<br>
<pre>
[mask]
mask_datatyoe    = "categorized"
mask_file_format = ".png"
; Gallbladder-Cancer 1+8 classes
;          RGB colors;
rgb_map = {(0,0,0):0, (255,40,40):1,(40,255,40):2,(40,40,255):3,(255,255,40):4,\
           (40,255,255):5,(255,40,255):6, (100,100,100):7,(255,255,255):8 }
</pre>

<b>Epoch change inference callback</b><br>
Enabled <a href="./src/EpochChangeInfereuncer.py">epoch_change_infer callback</a></b>.<br>
<pre>
[train]
epoch_change_infer       = True
epoch_change_infer_dir   =  "./epoch_change_infer"
num_infer_images         = 6
</pre>

By using this callback, on every epoch_change, the inference procedure can be called
 for 6 images in <b>mini_test</b> folder. This will help you confirm how the predicted mask changes 
 at each epoch during your training process.<br> <br> 

<b>Epoch_change_inference output at starting (epoch 1,2,3)</b><br>
<img src="./projects/TensorFlowFlexUNet/Gallbladder-Cancer/asset/epoch_change_infer_at_start.png" width="1024" height="auto"><br>
<br>
<b>Epoch_change_inference output at middlepoint (epoch 16,17,18)</b><br>
<img src="./projects/TensorFlowFlexUNet/Gallbladder-Cancer/asset/epoch_change_infer_at_middlepoint.png" width="1024" height="auto"><br>
<br>
<b>Epoch_change_inference output at ending (epoch 33,34,35)</b><br>
<img src="./projects/TensorFlowFlexUNet/Gallbladder-Cancer/asset/epoch_change_infer_at_end.png" width="1024" height="auto"><br>
<br>
In this experiment, the training process was stopped at epoch 35 by EarlyStoppingCallback.<br><br>
<img src="./projects/TensorFlowFlexUNet/Gallbladder-Cancer/asset/train_console_output_at_epoch35.png" width="1024" height="auto"><br>
<br>

<a href="./projects/TensorFlowFlexUNet/Gallbladder-Cancer/eval/train_metrics.csv">train_metrics.csv</a><br>
<img src="./projects/TensorFlowFlexUNet/Gallbladder-Cancer/eval/train_metrics.png" width="520" height="auto"><br>

<br>
<a href="./projects/TensorFlowFlexUNet/Gallbladder-Cancer/eval/train_losses.csv">train_losses.csv</a><br>
<img src="./projects/TensorFlowFlexUNet/Gallbladder-Cancer/eval/train_losses.png" width="520" height="auto"><br>
<br>
<h3>
4 Evaluation
</h3>
Please move to <b>./projects/TensorFlowFlexUNet/Gallbladder-Cancer</b> folder,<br>
and run the following bat file to evaluate TensorFlowFlexUNet model for Gallbladder-Cancer.<br>
<pre>
./2.evaluate.bat
</pre>
This bat file simply runs the following command.
<pre>
python ../../../src/TensorFlowFlexUNetEvaluator.py ./train_eval_infer.config
</pre>

Evaluation console output:<br>
<img src="./projects/TensorFlowFlexUNet/Gallbladder-Cancer/asset/evaluate_console_output_at_epoch35.png" width="1024" height="auto">
<br><br>

<a href="./projects/TensorFlowFlexUNet/Gallbladder-Cancer/evaluation.csv">evaluation.csv</a><br>
The loss (categorical_crossentropy) to this Gallbladder-Cancer/test was low, and dice_coef_multiclass high as shown below.
<br>
<pre>
categorical_crossentropy,0.0049
dice_coef_multiclass,0.9974
</pre>
<br>

<h3>
5 Inference
</h3>
Please move to <b>./projects/TensorFlowFlexUNet/Gallbladder-Cancer</b> folder<br>
,and run the following bat file to infer segmentation regions for images by the Trained-TensorFlowFlexUNet model for Gallbladder-Cancer.<br>
<pre>
>./3.infer.bat
</pre>
This simply runs the following command.
<pre>
>python ../../../src/TensorFlowFlexUNetInferencer.py ./train_eval_infer.config
</pre>
<hr>
<b>mini_test_images</b><br>
<img src="./projects/TensorFlowFlexUNet/Gallbladder-Cancer/asset/mini_test_images.png" width="1024" height="auto"><br>
<b>mini_test_mask(ground_truth)</b><br>
<img src="./projects/TensorFlowFlexUNet/Gallbladder-Cancer/asset/mini_test_masks.png" width="1024" height="auto"><br>

<hr>
<b>Inferred test masks</b><br>
<img src="./projects/TensorFlowFlexUNet/Gallbladder-Cancer/asset/mini_test_output.png" width="1024" height="auto"><br>
<br>
<hr>
<b>Enlarged images and masks for  Gallbladder-Cancer Images of 512x512 pixels</b><br>
As shown below, the inferred masks predicted by our segmentation model trained on the 
PNG dataset appear similar to the ground truth masks.<br><br>
<a href="#color-class-mapping-table">Color class mapping table</a>
<table>
<tr>
<th>Image</th>
<th>Mask (ground_truth)</th>
<th>Inferred-mask</th>
</tr>

<tr>
<td><img src="./projects/TensorFlowFlexUNet/Gallbladder-Cancer/mini_test/images/11871.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Gallbladder-Cancer/mini_test/masks/11871.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Gallbladder-Cancer/mini_test_output/11871.png" width="320" height="auto"></td>
</tr>

<tr>
<td><img src="./projects/TensorFlowFlexUNet/Gallbladder-Cancer/mini_test/images/10219.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Gallbladder-Cancer/mini_test/masks/10219.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Gallbladder-Cancer/mini_test_output/10219.png" width="320" height="auto"></td>
</tr>

<tr>
<td><img src="./projects/TensorFlowFlexUNet/Gallbladder-Cancer/mini_test/images/11391.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Gallbladder-Cancer/mini_test/masks/11391.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Gallbladder-Cancer/mini_test_output/11391.png" width="320" height="auto"></td>
</tr>


<tr>
<td><img src="./projects/TensorFlowFlexUNet/Gallbladder-Cancer/mini_test/images/15449.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Gallbladder-Cancer/mini_test/masks/15449.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Gallbladder-Cancer/mini_test_output/15449.png" width="320" height="auto"></td>
</tr>

<tr>
<td><img src="./projects/TensorFlowFlexUNet/Gallbladder-Cancer/mini_test/images/16298.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Gallbladder-Cancer/mini_test/masks/16298.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Gallbladder-Cancer/mini_test_output/16298.png" width="320" height="auto"></td>
</tr>

<tr>
<td><img src="./projects/TensorFlowFlexUNet/Gallbladder-Cancer/mini_test/images/18970.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Gallbladder-Cancer/mini_test/masks/18970.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Gallbladder-Cancer/mini_test_output/18970.png" width="320" height="auto"></td>
</tr>
</table>
<hr>
<br>
<h3>
References
</h3>
<b>1. Enhanced Catch Fish Optimization Algorithm: Application in Multi-Threshold Segmentation for Gallbladder Cancer CT Scans</b><br>
Qinshao Wei, Zongpeng Huang, Hong Huang, Zhuoheng Chen, Baosheng LiAuthors Info & Claims<br>
<a href="https://dl.acm.org/doi/10.1145/3722405.3722411">https://dl.acm.org/doi/10.1145/3722405.3722411</a>
<br><br>

<b>2. GBCHV an advanced deep learning anatomy aware model for 
accurate classification of gallbladder cancer utilizing ultrasound images</b><br>
Md. Zahid Hasan, Md. Awlad Hossen Rony, Sadia Sultana Chowa, Md. Rahad Islam Bhuiyan & Ahmed A. Moustafa<br>
<a href="https://www.nature.com/articles/s41598-025-89232-5">
https://www.nature.com/articles/s41598-025-89232-5
</a>
<br><br>
<b>3. TensorFlow-FlexUNet-Image-Segmentation-Model</b><br>
Toshiyuki Arai<br>
<a href="https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Model">
https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Model
</a>

