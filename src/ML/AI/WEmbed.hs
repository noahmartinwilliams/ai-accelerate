{-# LANGUAGE GADTs, FlexibleContexts, ScopedTypeVariables #-}
module ML.AI.WEmbed where

import Data.Array.Accelerate as A
import Data.Array.Accelerate.Matrix 
import Data.Random.Normal
import Data.Map
import Prelude as P
import System.Random

data WEmbed f a b where
    WEmbed :: Int -> (Map a (Vector f, Vector f, Vector f) ) -> b -> WEmbed f a b

addWordEmbed :: forall f a b. (P.Floating f, Random f, P.Ord a, A.Floating f, P.Eq a ) => StdGen -> WEmbed f a b -> a -> (StdGen, WEmbed f a b)
addWordEmbed g (WEmbed numDims oldMap b ) a = do
    let norms = normals g :: [f]
        g' = mkStdGen ((randoms g :: [Int]) P.!! 0)
        q = P.take numDims norms
        k = P.take numDims (P.drop numDims norms)
        v = P.take numDims (P.drop (2 * numDims) norms)
        q' = A.fromList (Z:.numDims) q
        k' = A.fromList (Z:.numDims) k
        v' = A.fromList (Z:.numDims) v
        newMap = Data.Map.insert a (q', k', v') oldMap
    (g', WEmbed numDims newMap b)
