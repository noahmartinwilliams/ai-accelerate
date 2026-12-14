{-# LANGUAGE RankNTypes, FlexibleContexts, GADTs, KindSignatures, ScopedTypeVariables, TypeOperators #-}
module ML.AI.OptimANN where

import Data.Array.Accelerate as A
import Data.Array.Accelerate.Matrix
import ML.AI.ANN
import ML.AI.Block
import ML.AI.ErrFn
import {-# SOURCE #-} ML.AI.Grad
import ML.AI.Layer
import ML.AI.Optim
import ML.AI.Types
import Prelude as P

data Grad = Grad
data OptimANNLayer o o' f a b = OptimANNLayer { oalLayer :: ANNLayer f a b, oalweights :: o f b a, oalbiases :: o' f b One }

data OptimANN o o' f a b where
    OptimANN :: (A.Floating f) => [OptimANNLayer o o' f a b] -> a -> b -> OptimANN o o' f a b 

data ANNOptimBlock = ANNOptimBlock

mkOptimANN :: (A.Fractional f, Optim o f b a, Optim o' f b One ) => ANN f a b -> o f b a -> o' f b One -> OptimANN o o' f a b
mkOptimANN (ANN [] a b ) _ _ = OptimANN [] a b
mkOptimANN (ANN ( h : t ) a b ) optimizer optimizer' = do
    let (OptimANN rest _ _) = mkOptimANN (ANN t a b) optimizer optimizer'
        matW = optimBuildForMat optimizer (lweights (annL h))
        matB = optimBuildForMat optimizer' (lbiases (annL h))
    OptimANN ((OptimANNLayer { oalLayer = h, oalweights = matW, oalbiases = matB }) : rest) a b

inferOptimANN :: (P.Fractional f, A.Ord f) => AccMat f a One -> OptimANN o o' f a b -> ([AccMat f a One], AccMat f b One)
inferOptimANN inp (OptimANN ls a b ) = let ann = ANN (P.map oalLayer ls) a b in
    let (r, AccMat outp _ _ ) = inferANN ann inp in (r, AccMat outp b One)

splitOptimANN :: (A.Fractional f, Optim o f b a, Optim o' f b One) => OptimANN o o' f a b -> (AccBlock f OptimBlock, ANN f a b)
splitOptimANN (OptimANN layers a b) = do
    let alayers = P.map oalLayer layers
        weights = P.map oalweights layers
        biases = P.map oalbiases layers
        optimizer weights' biases' r = appendAccBlocks (appendAccBlocks (optim2block weights' OptimBlock) (optim2block biases' OptimBlock) OptimBlock ) r OptimBlock
        optimizerBlock = P.foldr (\(ws, bs) -> \r -> optimizer ws bs r) (accEmptyBlock OptimBlock) (P.zip weights biases)
    (optimizerBlock, ANN alayers a b)

block2annOptim :: forall f o o' a b. (Optim o f b a, Optim o' f b One, A.Floating f) => ANNBlInfo -> AccBlock f (ANNBlock, a, b) -> OptimANN o o' f a b
block2annOptim (ANNBlInfo []) (AccBlock _ (ANNBlock, a', b')) = OptimANN [] a' b'
block2annOptim (ANNBlInfo (blinfo : rest)) ablock@(AccBlock _ (ANNBlock, a', b')) = do
    let (l, r) = block2annLayer blinfo ablock
        (wo, r') = block2optim r b' a' (ANNBlock, b', a')
        (bo, (AccBlock r'' _)) = block2optim r' b' One (ANNBlock, b', One)
        (OptimANN lrest _ _) = block2annOptim (ANNBlInfo rest) (AccBlock r'' (ANNBlock, a', b'))
    (OptimANN ((OptimANNLayer { oalLayer = l, oalweights = wo, oalbiases = bo}) : lrest) a' b')

annOptim2block :: forall f o o' a b. (Optim o f b a, Optim o' f b One, A.Floating f) => OptimANN o o' f a b -> AccBlock f (ANNOptimBlock, a, b) 
annOptim2block (OptimANN [] a b ) = accEmptyBlock (ANNOptimBlock, a, b)
annOptim2block (OptimANN (h : t) a b ) = do 
    let (OptimANNLayer { oalLayer = l, oalweights = we, oalbiases = bi }) = h
        (_, block) = ann2block (ANN [l] a b)
        block' = annOptim2block (OptimANN t a b)
        typ = (ANNOptimBlock, a, b)
    (appendAccBlocks (appendAccBlocks block (appendAccBlocks (optim2block we typ) (optim2block bi typ) typ) typ) block' typ) 

bpANN :: (A.Fractional f, Optim o f b a, Optim o' f b One) => OptimANN o o' f a b -> AccBlock f a -> OptimANN o o' f a b
bpANN (OptimANN ls a c) accblock = do
    let grads = block2grad (P.length ls) accblock a c
        layers = P.map oalLayer ls
        layersL = P.map annL layers
        w = P.zipWith3 optim (P.map (oalweights) ls) (P.map lweights layersL) (P.map P.fst grads)
        b = P.zipWith3 optim (P.map (oalbiases) ls) (P.map lbiases layersL) (P.map P.snd grads)
        b' = P.map P.snd b
        w' = P.map P.snd w
        layers' = P.zipWith3 (\x -> \y -> \z -> x { annL = Layer { lweights = y, lbiases = z}}) layers (w') (b')
        optims = P.zipWith3 (\x -> \y -> \z -> OptimANNLayer { oalLayer = x, oalweights = y, oalbiases = z}) layers' (P.map P.fst w) (P.map P.fst b)
    OptimANN optims a c


trainANNFn :: forall f a b (o :: * -> * -> * -> *) (o' :: * -> * -> * -> *). (A.Ord f, A.Floating f, P.Fractional f, Optim o f b a, Optim o' f b One) => Int -> ErrFn -> a -> b -> ANNBlInfo -> Acc (Scalar f, (Vector Int, Vector f)) -> Acc (Matrix f, Matrix f) -> (OptimANN o o' f a b, Acc (Scalar f, (Vector Int, Vector f)))
trainANNFn batchSize efn a' b' bli optimV sample = do
    let (inp, outp) = A.unlift sample :: (Acc (Matrix f), Acc (Matrix f))
        inp' = A.transpose inp
        outp' = A.transpose outp
        (_, optimV') = A.unlift optimV :: (Acc (Scalar f), Acc (Vector Int, Vector f))
        optimizer = block2annOptim bli (AccBlock optimV' (ANNBlock, a', b')) :: OptimANN o o' f a b
        (_, ann) = splitOptimANN optimizer
        nullg = A.unlift $ getNullGrads optimizer :: (Acc (Vector Int), Acc (Vector f))
        nullErr = use (A.fromList (Z) [(P.realToFrac 0.0)] :: Scalar f)
        final = (awhile condition (trainANNFn' batchSize efn a' b' ann) (A.lift (inp', outp', nullg, nullErr)) :: Acc (Matrix f, Matrix f, (Vector Int, Vector f), Scalar f))
        (_, _, grads, bpe) = A.unlift final :: (Acc (Matrix f), Acc (Matrix f), Acc (Vector Int, Vector f), Acc (Scalar f))
        optim' = bpANN optimizer (AccBlock grads a') 
        (AccBlock optim'' _) = annOptim2block optim'
    (optimizer, A.lift (bpe, optim'')) where

        condition :: A.Floating f => Acc (Matrix f, Matrix f, (Vector Int, Vector f), Scalar f) -> Acc (Scalar Bool)
        condition t = do
            let (inp'', _, _, _) = A.unlift t :: (Acc (Matrix f), Acc (Matrix f), Acc (Vector Int, Vector f), Acc (Scalar f))
            (A.unit ((A.null inp'') A.== (constant False)))

        getNullGrads :: (A.Floating f, Optim o f b a, Optim o' f b One) => OptimANN o o' f a b -> Acc (Vector Int, Vector f) 
        getNullGrads (OptimANN layers _ _) = do
            let (AccBlock ret _) = P.foldr (\x -> \y -> appendAccBlocks x y Grad) (accEmptyBlock Grad) (P.map getNullGradsLayer layers)
            ret

        getNullGradsLayer :: (A.Floating f, Optim o f b a, Optim o' f b One) => OptimANNLayer o o' f a b -> AccBlock f Grad
        getNullGradsLayer (OptimANNLayer { oalLayer = ANNLayer { annL = Layer { lweights = w, lbiases = b}}}) = do
            let w' = accMatGetBlock (matMap w (\_ -> constant 0.0)) Grad
                b' = accMatGetBlock (matMap b (\_ -> constant 0.0)) Grad
            appendAccBlocks w' b' Grad

trainANNFn' :: forall f a b. (A.Floating f, P.Fractional f, A.Ord f) => Int -> ErrFn -> a -> b -> ANN f a b -> Acc (Matrix f , Matrix f, (Vector Int, Vector f), Scalar f) -> Acc (Matrix f, Matrix f, (Vector Int, Vector f), Scalar f)
trainANNFn' bsize efn a' b' ann input = do
    let (inp, outp, grads, bpe) = A.unlift input :: (Acc (Matrix f), Acc (Matrix f), Acc (Vector Int, Vector f), Acc (Scalar f))
        (prevIns, outp') = inferANN ann (AccMat (A.take (constant 1) inp) a One)
        (AccMat bp _ One) = (derrFn efn ) (AccMat (A.take (constant 1) outp) a One) outp'
        (AccMat bpe' a One) = (errFn efn) (AccMat (A.take (constant 1) outp) a One) outp'
        (grads', _) = gradANN bsize ann prevIns (AccMat bp b' One)
        gradBlock = grad2block grads' Grad
        (AccBlock gradBlock' _) = gradAddDs (AccBlock grads Grad) gradBlock
        inp' = A.drop (constant 1) ( inp)
        outp'' = A.drop (constant 1) ( outp)
    (A.lift (inp', outp'', gradBlock', (A.zipWith (+) bpe (A.sum (A.flatten bpe') ))))
