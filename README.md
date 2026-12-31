# CIFAR-10 CNN Classifier

Just messing with PyTorch on the CIFAR-10 dataset after having taken CPSC 340, with basically only theory expertise: this code is certainly
not as optimized as can be. 

A testing accuracy of ~70.5% has been achieved using this model: unfortunately, my will to exist diminished faster than the validation error, 
so I have decided to forgo playing with the hyperparameters or data further. Regardless, a couple of additions could be interesting for the
future. 

**To possibly do in the future:**
- Using cross-validation with a hyperparameter grid search

- Adding translations to data augmentation (it seems that altering the brightness and horizontal orientation didn't do very much)

- Implementing different augmentations across epochs, rather than reusing the same ones

- Give the accuracy a tangible accuracy rather than just an arbitrary loss number

- Standardizing input data to have a mean of 0, and a variance of 1 over colour channels
