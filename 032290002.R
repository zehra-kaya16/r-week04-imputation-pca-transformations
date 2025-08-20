library(modeldata)
data(ames)


library(visdat)
vis_miss(ames)



library(recipes)

recipe_mean <- recipe(Sale_Price ~ ., data = ames) %>%
  step_impute_mean(all_numeric_predictors()) %>%
  prep()

ames_mean <- bake(recipe_mean, new_data = NULL)



library(ggplot2)

ggplot(ames_mean, aes(x = Gr_Liv_Area)) + 
  geom_histogram(binwidth = 100) + 
  ggtitle("Ortalama ile Doldurma")



recipe_knn <- recipe(Sale_Price ~ ., data = ames) %>%
  step_impute_knn(all_predictors(), neighbors = 5) %>%
  prep()

ames_knn <- bake(recipe_knn, new_data = NULL)



ggplot(ames_knn, aes(x = Gr_Liv_Area)) + 
  geom_histogram(binwidth = 100, fill = "skyblue", color = "black") + 
  ggtitle("KNN İmputation Sonrası Gr_Liv_Area Dağılımı") +
  xlab("Gr_Liv_Area") +
  ylab("Frekans")



recipe_tree <- recipe(Sale_Price ~ ., data = ames) %>%
  step_impute_bag(all_predictors()) %>%
  prep()

ames_tree <- bake(recipe_tree, new_data = NULL)



ggplot(ames_tree, aes(x = Gr_Liv_Area)) +
  geom_histogram(binwidth = 100, fill = "lightgreen", color = "black") +
  ggtitle("Tree-Based (bagimpute) Imputation Sonrası Gr_Liv_Area Dağılımı") +
  xlab("Gr_Liv_Area") +
  ylab("Frekans")




# Uygulama 2


wine <- read.csv("https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv", sep = ";")


library(recipes)

recipe_pca <- recipe(quality ~ ., data = wine) %>%
  step_center(all_predictors()) %>%
  step_scale(all_predictors()) %>%
  step_nzv(all_predictors()) %>%
  step_pca(all_predictors(), threshold = 0.95) %>%
  prep()

wine_pca <- bake(recipe_pca, new_data = NULL)



library(ggplot2)

ggplot(wine_pca, aes(x = PC1, y = PC2, color = as.factor(quality))) +
  geom_point(alpha = 0.7) +
  labs(title = "PCA Sonrası İlk İki Bileşen", x = "PC1", y = "PC2", color = "Kalite")




# Uygulama 3

house <- read.csv("train.csv")


house$Sale_Price_log <- log(house$SalePrice)



library(recipes)

recipe_bc <- recipe(SalePrice ~ ., data = house) %>%
  step_BoxCox(all_outcomes()) %>%
  prep()

house_bc <- bake(recipe_bc, new_data = NULL)



library(caret)
library(tidyverse)
library(dplyr)
library(kknn)
library(yardstick)

house_clean <- house %>%
  select(where(is.numeric)) %>%
  na.omit()


set.seed(123)
ctrl <- trainControl(method = "cv", number = 5)

# Ham model - RF
model_rf_raw <- train(SalePrice ~ ., data = house_clean, method = "rf", trControl = ctrl)


# Log model - RF
model_rf_log <- train(Sale_Price_log ~ ., data = house_log_clean, method = "rf", trControl = ctrl)



house_bc_clean <- house_bc %>%
  select(where(is.numeric)) %>%
  na.omit()

# Box-Cox model - RF
model_rf_bc <- train(SalePrice ~ ., data = house_bc_clean, method = "rf", trControl = ctrl)




library(Metrics)

# Ham veri
pred_raw <- predict(model_rf_raw, newdata = house_clean)
rmse_raw <- rmse(house_clean$SalePrice, pred_raw)

# Log dönüşüm (geri dönüştürmeyi unutma)
pred_log <- exp(predict(model_rf_log, newdata = house_log_clean))
rmse_log <- rmse(house_log_clean$SalePrice, pred_log)

# Box-Cox (doğrudan kullanılabilir)
pred_bc <- predict(model_rf_bc, newdata = house_bc_clean)
rmse_bc <- rmse(house_bc_clean$SalePrice, pred_bc)



cat("Ham Model RMSE:", rmse_raw, "\n")
cat("Log Dönüşümlü Model RMSE:", rmse_log, "\n")
cat("Box-Cox Dönüşümlü Model RMSE:", rmse_bc, "\n")
