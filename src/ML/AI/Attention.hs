{-# LANGUAGE FlexibleContexts #-}
module ML.AI.Attention where

import Data.Array.Accelerate as A
import Data.Array.Accelerate.Matrix
import Data.Map
import ML.AI.ActFuncs
import ML.AI.WEmbed
import Prelude as P

sdpAttention :: (A.Ord f, P.Fractional f, A.Floating f) => Int -> Maybe (AccMat f a b) -> AccMat f a b -> AccMat f c b -> AccMat f c d -> AccMat f a d
sdpAttention dk Nothing query key value = do
    let scaled = (sqrt (constant (1.0 / (P.fromIntegral dk )))) `matScale` (query `matMul` (matTransp key)) 
        softmaxed = actFunc SoftMax scaled
    softmaxed `matMul` value

