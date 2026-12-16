module Types where

import Control.Monad.Reader
import Control.Monad.State
import Control.Monad.Cont
import Data.Map
import ML.AI
import System.IO

data OptimType = AdamOptimType | SGDOptimType 
data LogEntry = StartLog | GotNaN | Completed

instance Show LogEntry where
    show StartLog = "starting log...\n"
    show GotNaN = "got NaN error.\n"
    show Completed = "done.\n"

data StM = Start | End deriving(Show)
data Command = OpenFile String IOMode | Quit

data Cnf = Cnf { cnfUseLogFile :: Maybe String, cnfOptimToUse :: OptimType, cnfNumInputs :: Int}
data St = St { stLogName :: String, stFiles :: Map String Handle, stLog :: [LogEntry], stMachine :: StM, stCommands :: [Command] }

type M = StateT St (Reader Cnf)
