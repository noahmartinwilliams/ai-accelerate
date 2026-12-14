{-# LANGUAGE RankNTypes, FlexibleContexts, ScopedTypeVariables #-}
module ML.AI.Grad where

import Data.Array.Accelerate as A
import Data.Array.Accelerate.Matrix
import ML.AI.ANN
import ML.AI.Block
import ML.AI.Types
import Prelude as P

block2grad :: forall float a b c . (A.Fractional float) => Int -> AccBlock float c -> a -> b -> [(AccMat float b a, AccMat float b One)]
grad2block :: forall float a b c. (A.Fractional float) => [(AccMat float b a, AccMat float b One)] -> c -> AccBlock float c
gradANN :: forall f a b. (P.Fractional f, A.Floating f, A.Ord f) => Int -> ANN f a b -> [AccMat f a One] -> AccMat f b One -> ([(AccMat f b a, AccMat f b One)], AccMat f a One)
gradAddDs :: forall f c. (A.Floating f) => AccBlock f c -> AccBlock f c -> AccBlock f c 
